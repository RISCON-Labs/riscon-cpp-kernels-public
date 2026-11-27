// SPDX-License-Identifier: MIT OR Apache-2.0
// qc/aad.hpp - adjoint algorithmic differentiation (reverse mode) with a
// flat memory tape, process-wide tape/node identities, opaque marks, and
// expression templates.
//
// References: Griewank & Walther (2008); Giles & Glasserman (2006);
// Hogan (ACM TOMS 2014); Savine (2018). Independent implementation.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace qc::aad {

using std::int32_t;
using std::size_t;
using std::uint32_t;
using std::uint64_t;

class AD;
struct UseTape;
namespace naive { struct Var; }

class Tape {
 public:
  using Node = int32_t;
  static constexpr Node kPassive = -1;
  static constexpr size_t kMaxNodes = size_t(std::numeric_limits<Node>::max());
  static constexpr size_t kMaxEntries = size_t(std::numeric_limits<uint32_t>::max());

  // Optional per-instance index and clear-epoch limits (clamped to the representable kMaxNodes /
  // kMaxEntries / UINT64_MAX limits, which are the defaults). Smaller limits bound tape growth
  // and let tests prove that new_input(), the AD::assign / naive::Var recorder preflight, and
  // clear() enforce their guards before mutating state without huge allocations or 2^64 loops.
  explicit Tape(size_t max_nodes = kMaxNodes, size_t max_entries = kMaxEntries,
                uint64_t max_clear_epoch = std::numeric_limits<uint64_t>::max())
      : uid_(next_global_uid()),
        max_nodes_(std::min(max_nodes, kMaxNodes)),
        max_entries_(std::min(max_entries, kMaxEntries)),
        max_clear_epoch_(max_clear_epoch) {}
  // Destroying a tape clears every reference this thread's activation state holds to it:
  // the thread-local active pointer (if this tape is active) AND the saved `prev` pointer of
  // every live UseTape guard on this thread that shadows it, so a nested guard can never
  // restore a dangling pointer on scope exit. Covers the destroying thread only. Defined
  // after UseTape below; never dereferences any other tape.
  ~Tape();
  Tape(const Tape&) = delete;
  Tape& operator=(const Tape&) = delete;
  Tape(Tape&&) = delete;
  Tape& operator=(Tape&&) = delete;

  // Opaque rewind/propagation checkpoint bound to a specific Tape instance and surviving prefix.
  class Mark {
   public:
    Mark() = default;
    size_t nodes() const { return nodes_; }
    size_t entries() const { return entries_; }

   private:
    friend class Tape;
    Mark(const Tape* owner, uint64_t tape_uid, uint64_t epoch, size_t n, size_t e, uint64_t tip_id)
        : owner_(owner), tape_uid_(tape_uid), epoch_(epoch), nodes_(n), entries_(e), tip_id_(tip_id) {}
    const Tape* owner_ = nullptr;
    uint64_t tape_uid_ = 0;
    uint64_t epoch_ = 0;
    size_t nodes_ = 0;
    size_t entries_ = 0;
    uint64_t tip_id_ = 0;  // id of node (nodes_ - 1), or 0 when nodes_ == 0
  };

  // Checked index-capacity guard (testable directly without huge allocations).
  static void check_representable_append(size_t cur_nodes, size_t add_nodes,
                                         size_t cur_entries, size_t add_entries,
                                         size_t max_nodes = kMaxNodes, size_t max_entries = kMaxEntries) {
    if (add_nodes > max_nodes || cur_nodes > max_nodes - add_nodes)
      throw std::overflow_error("aad: tape node count exceeds node index limit");
    if (add_entries > max_entries || cur_entries > max_entries - add_entries)
      throw std::overflow_error("aad: tape entry count exceeds entry offset limit");
  }

  uint64_t uid() const { return uid_; }
  size_t max_nodes() const { return max_nodes_; }
  size_t max_entries() const { return max_entries_; }

  uint64_t node_id(Node k) const {
    if (k < 0 || size_t(k) >= ids_.size()) return 0;
    return ids_[size_t(k)];
  }
  bool is_live(Node k, uint64_t expected_id) const {
    return k >= 0 && expected_id != 0 && size_t(k) < ids_.size() && ids_[size_t(k)] == expected_id;
  }

  Mark mark() const {
    require_no_uncommitted();
    const uint64_t tip = ids_.empty() ? 0ull : ids_.back();
    return Mark(this, uid_, clear_epoch_, end_.size(), arg_.size(), tip);
  }
  void validate_mark(const Mark& m) const {
    if (m.owner_ != this || m.tape_uid_ != uid_)
      throw std::logic_error("aad: Mark belongs to a different, destroyed, or default-constructed Tape");
    if (m.epoch_ != clear_epoch_) throw std::logic_error("aad: Mark was invalidated by clear()");
    if (m.nodes_ > end_.size() || m.entries_ > arg_.size())
      throw std::logic_error("aad: Mark refers beyond current tape length");
    if (m.nodes_ == 0) {
      if (m.entries_ != 0 || m.tip_id_ != 0) throw std::logic_error("aad: corrupted empty Mark");
      return;
    }
    if (ids_[m.nodes_ - 1] != m.tip_id_ || size_t(end_[m.nodes_ - 1]) != m.entries_)
      throw std::logic_error("aad: Mark refers to a discarded or overwritten tape history");
  }
  struct Capacities {
    size_t end = 0, ids = 0, arg = 0, partial = 0, adj = 0;
    const void* end_ptr = nullptr;
    const void* ids_ptr = nullptr;
    const void* arg_ptr = nullptr;
    const void* partial_ptr = nullptr;
    const void* adj_ptr = nullptr;
    bool operator==(const Capacities&) const = default;
  };
  Capacities capacities() const {
    return {end_.capacity(), ids_.capacity(), arg_.capacity(), partial_.capacity(), adj_.capacity(),
            end_.data(), ids_.data(), arg_.data(), partial_.data(), adj_.data()};
  }
// Internal test-only hooks (ODR warning: QC_MC_INTERNAL_TEST_HOOKS alters inline Tape::rewind()
// and must be defined identically across all translation units linked into a binary; never define
// in consumer builds).
#ifdef QC_MC_INTERNAL_TEST_HOOKS
  struct RewindCapProbe {
    Capacities before{};
    Capacities after{};
    bool fired = false;
  };
  static RewindCapProbe*& rewind_cap_probe() {
    thread_local RewindCapProbe* p = nullptr;
    return p;
  }
#endif
  void rewind(const Mark& m) {
    validate_mark(m);
#ifdef QC_MC_INTERNAL_TEST_HOOKS
    RewindCapProbe* const rcp = rewind_cap_probe();
    if (rcp) rcp->before = capacities();
#endif
    end_.resize(m.nodes_);
    ids_.resize(m.nodes_);
    arg_.resize(m.entries_);
    partial_.resize(m.entries_);
    if (adj_.size() > m.nodes_) adj_.resize(m.nodes_);
#ifdef QC_MC_INTERNAL_TEST_HOOKS
    if (rcp) {
      rcp->after = capacities();
      rcp->fired = true;
    }
#endif
  }
  static uint64_t next_epoch_checked(uint64_t& epoch,
                                     uint64_t max_epoch = std::numeric_limits<uint64_t>::max()) {
    if (epoch >= max_epoch)
      throw std::overflow_error("aad: clear() epoch space exhausted");
    return ++epoch;
  }
  void clear() {
    next_epoch_checked(clear_epoch_, max_clear_epoch_);
    end_.clear(); ids_.clear(); arg_.clear(); partial_.clear(); adj_.clear();
  }

  // RAW index accessor: bounds-checked only (std::out_of_range). It does NOT verify handle
  // identity, so a stale index whose slot was reused after rewind()/clear() is accepted. Use
  // adjoint(Node, expected_id), AD::adjoint() or naive::Var::adjoint() for identity checks.
  double& adjoint(Node k) {
    if (k < 0 || size_t(k) >= end_.size()) throw std::out_of_range("aad: node index out of range");
    ensure_adj();
    return adj_[size_t(k)];
  }
  // Identity-checked accessors: the node at index k must still carry the process-wide id
  // the handle was issued with (std::logic_error for stale, rewound, cleared, reused-slot,
  // passive or out-of-range handles). The const overload never resizes adjoint storage.
  double& adjoint(Node k, uint64_t expected_id) {
    if (!is_live(k, expected_id))
      throw std::logic_error("aad: adjoint() node identity mismatch (stale, rewound, cleared, or foreign handle)");
    ensure_adj();
    return adj_[size_t(k)];
  }
  double adjoint(Node k, uint64_t expected_id) const {
    if (!is_live(k, expected_id))
      throw std::logic_error("aad: adjoint() node identity mismatch (stale, rewound, cleared, or foreign handle)");
    return adjoint_or_zero(k);
  }
  double adjoint_or_zero(Node k) const { return (k >= 0 && size_t(k) < adj_.size()) ? adj_[size_t(k)] : 0.0; }
  void ensure_adj() { if (adj_.size() < end_.size()) adj_.resize(end_.size(), 0.0); }
  void zero_adjoints() { std::fill(adj_.begin(), adj_.end(), 0.0); ensure_adj(); }

  void propagate(Node from, Node stop = 0) {
    require_no_uncommitted();
    if (end_.empty()) return;
    if (from < 0 || stop < 0 || from < stop || size_t(from) >= end_.size())
      throw std::out_of_range("aad: invalid propagate node range");
    ensure_adj();
    double* adj = adj_.data();
    const int32_t* arg = arg_.data();
    const double* par = partial_.data();
    for (Node k = from; k >= stop; --k) {
      const double a = adj[k];
      if (a == 0.0) continue;
      const uint32_t b = k ? end_[size_t(k) - 1] : 0, e = end_[size_t(k)];
      for (uint32_t p = b; p < e; ++p) adj[arg[p]] += par[p] * a;
    }
  }
  void propagate_all() { if (!end_.empty()) propagate(Node(end_.size() - 1), 0); }
  void propagate_to(const Mark& m) {
    validate_mark(m);
    if (end_.size() > m.nodes_) propagate(Node(end_.size() - 1), Node(m.nodes_));
  }

  size_t nodes() const { return end_.size(); }
  size_t entries() const { return arg_.size(); }
  // Live logical payload bytes currently occupied on the tape (end + ids + arg + partial + adj).
  size_t bytes() const {
    return end_.size() * sizeof(uint32_t) + ids_.size() * sizeof(uint64_t) +
           arg_.size() * (sizeof(int32_t) + sizeof(double)) + adj_.size() * sizeof(double);
  }
  // Backing vector allocated capacity in bytes (retained across rewinds).
  size_t allocated_bytes() const {
    return end_.capacity() * sizeof(uint32_t) + ids_.capacity() * sizeof(uint64_t) +
           arg_.capacity() * sizeof(int32_t) + partial_.capacity() * sizeof(double) +
           adj_.capacity() * sizeof(double);
  }

  static Tape*& active() { thread_local Tape* t = nullptr; return t; }

  // Exhaustion-checked identity allocation on a caller-supplied counter: returns the next
  // value in 1..UINT64_MAX and never wraps, so it can never return 0 (the reserved "no
  // identity" value rejected by is_live) or reissue an earlier identity. Once the counter
  // reaches UINT64_MAX every further call throws std::overflow_error and leaves the counter
  // saturated. Exposed so the exhaustion boundary is testable on a bounded local counter.
  static uint64_t next_uid_checked(std::atomic<uint64_t>& counter) {
    uint64_t cur = counter.load(std::memory_order_relaxed);
    for (;;) {
      if (cur == std::numeric_limits<uint64_t>::max())
        throw std::overflow_error("aad: process-wide identity space exhausted");
      if (counter.compare_exchange_weak(cur, cur + 1, std::memory_order_relaxed)) return cur + 1;
    }
  }

  // Reserve a disjoint process-wide range [lo, hi] (1 <= lo <= hi <= UINT64_MAX) of up to
  // `block_size` unique identities in a single atomic operation so multi-threaded tape workers
  // never contend on a shared counter per node while keeping every node ID process-wide unique.
  static std::pair<uint64_t, uint64_t> next_uid_block_checked(std::atomic<uint64_t>& counter, uint64_t block_size) {
    const uint64_t want = block_size == 0 ? 1 : block_size;
    uint64_t cur = counter.load(std::memory_order_relaxed);
    for (;;) {
      if (cur == std::numeric_limits<uint64_t>::max())
        throw std::overflow_error("aad: process-wide identity space exhausted");
      const uint64_t avail = std::numeric_limits<uint64_t>::max() - cur;
      const uint64_t take = avail < want ? avail : want;
      if (counter.compare_exchange_weak(cur, cur + take, std::memory_order_relaxed))
        return {cur + 1, cur + take};
    }
  }

 private:
  friend class AD;
  friend struct UseTape;
  friend struct naive::Var;

  static constexpr uint64_t kNodeIdBlockSize = 65536;

  // Innermost live UseTape guard on this thread (head of the intrusive guard chain).
  static UseTape*& use_top() { thread_local UseTape* u = nullptr; return u; }

  static std::atomic<uint64_t>& global_uid_counter() {
    static std::atomic<uint64_t> counter{0};
    return counter;
  }

  static uint64_t next_global_uid() {
    return next_uid_checked(global_uid_counter());
  }

  uint64_t next_node_id() {
    if (next_id_ == 0) {
      const auto [lo, hi] = next_uid_block_checked(global_uid_counter(), kNodeIdBlockSize);
      next_id_ = lo;
      id_block_end_ = hi;
    }
    const uint64_t id = next_id_;
    next_id_ = (id == id_block_end_) ? 0 : (id + 1);
    return id;
  }

  size_t committed_entries() const { return end_.empty() ? 0u : size_t(end_.back()); }
  void require_no_uncommitted() const {
    if (arg_.size() != committed_entries())
      throw std::logic_error("aad: uncommitted dependencies present on Tape");
  }

  Node new_input() {
    require_no_uncommitted();
    check_representable_append(end_.size(), 1, arg_.size(), 0, max_nodes_, max_entries_);
    const size_t n0 = end_.size();
    try {
      end_.push_back(uint32_t(arg_.size()));
      ids_.push_back(next_node_id());
    } catch (...) {
      end_.resize(n0);
      ids_.resize(n0);
      throw;
    }
    return Node(end_.size() - 1);
  }

  void push(Node a, double d) {
    if (a < 0 || size_t(a) >= end_.size())
      throw std::out_of_range("aad: dependency node index out of range");
    check_representable_append(end_.size(), 0, arg_.size(), 1, max_nodes_, max_entries_);
    const size_t e0 = arg_.size();
    try {
      arg_.push_back(a);
      partial_.push_back(d);
    } catch (...) {
      arg_.resize(e0);
      partial_.resize(e0);
      throw;
    }
  }
  size_t open_size() const { return arg_.size(); }
  Node end_node() {
    check_representable_append(end_.size(), 1, arg_.size(), 0, max_nodes_, max_entries_);
    const size_t n0 = end_.size();
    try {
      end_.push_back(uint32_t(arg_.size()));
      ids_.push_back(next_node_id());
    } catch (...) {
      end_.resize(n0);
      ids_.resize(n0);
      throw;
    }
    return Node(end_.size() - 1);
  }
  void abandon(size_t open) {
    const size_t committed = end_.empty() ? 0u : size_t(end_.back());
    if (open < committed || open > arg_.size())
      throw std::logic_error("aad: rollback boundary violates committed tape prefix");
    arg_.resize(open);
    partial_.resize(open);
  }

  const uint64_t uid_;
  const size_t max_nodes_;
  const size_t max_entries_;
  const uint64_t max_clear_epoch_;
  std::vector<uint32_t> end_;
  std::vector<uint64_t> ids_;
  std::vector<int32_t> arg_;
  std::vector<double> partial_;
  std::vector<double> adj_;
  uint64_t clear_epoch_ = 0;  // incremented on clear() to invalidate pre-clear marks
  uint64_t next_id_ = 0;      // next unused process-wide unique ID in this tape's private block (0 = empty)
  uint64_t id_block_end_ = 0; // inclusive upper bound of this tape's private ID block
};

// RAII: make a tape the active one for this thread (non-copyable, non-movable). Guards are
// linked into a thread-local intrusive chain so that ~Tape() can null the saved `prev` of
// every guard shadowing the dying tape. A guard must be destroyed on the thread that
// created it; the destructor unlinks itself wherever it sits in the chain, so even a
// non-LIFO (heap-allocated) guard cannot leave a dangling chain link.
struct UseTape {
  Tape* prev;
  explicit UseTape(Tape& t) : prev(Tape::active()), up_(Tape::use_top()) {
    Tape::use_top() = this;
    Tape::active() = &t;
  }
  UseTape(const UseTape&) = delete;
  UseTape& operator=(const UseTape&) = delete;
  UseTape(UseTape&&) = delete;
  UseTape& operator=(UseTape&&) = delete;
  ~UseTape() {
    if (Tape::use_top() == this) {
      Tape::use_top() = up_;
      Tape::active() = prev;
      return;
    }
    for (UseTape* u = Tape::use_top(); u; u = u->up_) {
      if (u->up_ == this) {
        u->up_ = up_;
        u->prev = prev;
        break;
      }
    }
  }

 private:
  friend class Tape;
  UseTape* up_;  // next-outer live guard on this thread
};

inline Tape::~Tape() {
  if (active() == this) active() = nullptr;
  for (UseTape* u = use_top(); u; u = u->up_)
    if (u->prev == this) u->prev = nullptr;
}

// ---- expression templates --------------------------------------------------
template <class E>
struct Expr {
  const E& self() const { return static_cast<const E&>(*this); }
};

template <class L, class R, class Op> struct Bin;
template <class A, class Op> struct Un;

struct Const : Expr<Const> {
  double v;
  static constexpr int kLeaves = 0;
  explicit Const(double x) : v(x) {}
  double value() const { return v; }
  bool active() const { return false; }

 private:
  friend class AD;
  template <class, class, class> friend struct Bin;
  template <class, class> friend struct Un;
  void push(double, Tape&) const {}
  void validate(const Tape&) const {}
  size_t count_active() const { return 0; }
};

class AD : public Expr<AD> {
 public:
  static constexpr int kLeaves = 1;
  AD() : v_(0.0), n_(Tape::kPassive), owner_addr_(0), tape_uid_(0), id_(0) {}
  AD(double x) : v_(x), n_(Tape::kPassive), owner_addr_(0), tape_uid_(0), id_(0) {}  // NOLINT: passive constant
  AD(const AD&) = default;
  AD& operator=(const AD&) = default;

  template <class E>
  AD(const Expr<E>& e) { assign(e.self()); }  // NOLINT
  template <class E>
  AD& operator=(const Expr<E>& e) { assign(e.self()); return *this; }
  AD& operator=(double x) { v_ = x; n_ = Tape::kPassive; owner_addr_ = 0; tape_uid_ = 0; id_ = 0; return *this; }

  void make_input() {
    Tape* t = Tape::active();
    if (!t) throw std::logic_error("aad: make_input() requires an active Tape");
    const Tape::Node node = t->new_input();
    n_ = node;
    owner_addr_ = reinterpret_cast<std::uintptr_t>(t);
    tape_uid_ = t->uid();
    id_ = t->node_id(node);
  }

  double value() const { return v_; }
  Tape::Node node() const { return n_; }
  std::uintptr_t owner_addr() const { return owner_addr_; }
  uint64_t tape_uid() const { return tape_uid_; }
  uint64_t id() const { return id_; }
  // True when this handle is attached to a tape node (regardless of whether that tape is still live).
  bool active() const { return n_ != Tape::kPassive || tape_uid_ != 0; }
  void require_live_if_active() const {
    if (!active()) return;
    Tape* t = Tape::active();
    if (!t)
      throw std::logic_error("aad: active AD operand used with no active Tape (ended UseTape scope or destroyed Tape)");
    if (owner_addr_ != reinterpret_cast<std::uintptr_t>(t) || tape_uid_ != t->uid() || !t->is_live(n_, id_))
      throw std::logic_error("aad: active AD variable used on a foreign, destroyed, rewound, or cleared Tape");
  }
  double& adjoint() const {
    Tape* t = Tape::active();
    if (n_ == Tape::kPassive || !t || owner_addr_ != reinterpret_cast<std::uintptr_t>(t) ||
        tape_uid_ != t->uid() || !t->is_live(n_, id_))
      throw std::logic_error("aad: adjoint() called on passive, foreign-tape, destroyed, or invalidated AD handle");
    return t->adjoint(n_, id_);
  }

  template <class E> AD& operator+=(const Expr<E>& e);
  template <class E> AD& operator-=(const Expr<E>& e);
  template <class E> AD& operator*=(const Expr<E>& e);
  template <class E> AD& operator/=(const Expr<E>& e);
  AD& operator+=(double x);
  AD& operator-=(double x);
  AD& operator*=(double x);
  AD& operator/=(double x);

 private:
  template <class, class, class> friend struct Bin;
  template <class, class> friend struct Un;

  void validate(const Tape& t) const {
    if (n_ == Tape::kPassive) return;
    if (owner_addr_ != reinterpret_cast<std::uintptr_t>(&t) || tape_uid_ != t.uid() || !t.is_live(n_, id_))
      throw std::logic_error("aad: active AD variable used on a foreign, destroyed, rewound, or cleared Tape");
  }
  size_t count_active() const { return (n_ == Tape::kPassive) ? 0u : 1u; }
  void push(double w, Tape& t) const {
    if (n_ == Tape::kPassive) return;
    if (owner_addr_ != reinterpret_cast<std::uintptr_t>(&t) || tape_uid_ != t.uid() || !t.is_live(n_, id_))
      throw std::logic_error("aad: active AD variable used on a foreign, destroyed, rewound, or cleared Tape");
    t.push(n_, w);
  }

  template <class E>
  void assign(const E& e) {
    const double v = e.value();
    Tape* t = Tape::active();
    if (!t) {
      // Fail closed: an expression with a tape-attached operand must never silently
      // degrade to a passive value (dropping its gradient) when no Tape is active.
      if (e.active())
        throw std::logic_error("aad: active AD operand used with no active Tape (ended UseTape scope or destroyed Tape)");
      v_ = v; n_ = Tape::kPassive; owner_addr_ = 0; tape_uid_ = 0; id_ = 0;
      return;
    }
    // Prevalidate every active leaf and check tape index/capacity limits BEFORE appending any
    // dependency so identity and index-limit failures leave both logical tape state AND backing
    // capacity unchanged. Allocation failures (std::bad_alloc) during recording roll back logical
    // sizes via abandon() without shrinking already-grown vector capacities.
    e.validate(*t);
    const size_t n_act = e.count_active();
    if (n_act > 0) {
      t->require_no_uncommitted();
      Tape::check_representable_append(t->nodes(), 1, t->entries(), n_act, t->max_nodes(), t->max_entries());
    }
    const size_t open = t->open_size();
    Tape::Node new_n = Tape::kPassive;
    std::uintptr_t new_owner_addr = 0;
    uint64_t new_uid = 0;
    uint64_t new_id = 0;
    try {
      e.push(1.0, *t);
      if (t->open_size() != open) {
        new_n = t->end_node();
        new_owner_addr = reinterpret_cast<std::uintptr_t>(t);
        new_uid = t->uid();
        new_id = t->node_id(new_n);
      }
    } catch (...) {
      t->abandon(open);
      throw;
    }
    v_ = v;
    n_ = new_n;
    owner_addr_ = new_owner_addr;
    tape_uid_ = new_uid;
    id_ = new_id;
  }
  double v_;
  Tape::Node n_;
  std::uintptr_t owner_addr_;
  uint64_t tape_uid_;
  uint64_t id_;
};

// Binary expression node: holds lightweight operands by value and caches values.
template <class L, class R, class Op>
struct Bin : Expr<Bin<L, R, Op>> {
  L l; R r; double lv, rv, v;
  static constexpr int kLeaves = L::kLeaves + R::kLeaves;
  Bin(const L& a, const R& b) : l(a), r(b), lv(a.value()), rv(b.value()), v(Op::f(lv, rv)) {}
  double value() const { return v; }
  bool active() const { return l.active() || r.active(); }

 private:
  friend class AD;
  template <class, class, class> friend struct Bin;
  template <class, class> friend struct Un;
  void validate(const Tape& t) const {
    if constexpr (L::kLeaves > 0) l.validate(t);
    if constexpr (R::kLeaves > 0) r.validate(t);
  }
  size_t count_active() const {
    size_t c = 0;
    if constexpr (L::kLeaves > 0) c += l.count_active();
    if constexpr (R::kLeaves > 0) c += r.count_active();
    return c;
  }
  void push(double w, Tape& t) const {
    if (w == 0.0) {
      if constexpr (L::kLeaves > 0) l.push(0.0, t);
      if constexpr (R::kLeaves > 0) r.push(0.0, t);
      return;
    }
    if constexpr (L::kLeaves > 0) l.push(w * Op::dl(lv, rv, v), t);
    if constexpr (R::kLeaves > 0) r.push(w * Op::dr(lv, rv, v), t);
  }
};

template <class A, class Op>
struct Un : Expr<Un<A, Op>> {
  A a; double av, v; double k;
  static constexpr int kLeaves = A::kLeaves;
  Un(const A& x, double kk = 0.0) : a(x), av(x.value()), v(Op::f(av, kk)), k(kk) {}
  double value() const { return v; }
  bool active() const { return a.active(); }

 private:
  friend class AD;
  template <class, class, class> friend struct Bin;
  template <class, class> friend struct Un;
  void validate(const Tape& t) const {
    if constexpr (A::kLeaves > 0) a.validate(t);
  }
  size_t count_active() const {
    if constexpr (A::kLeaves > 0) return a.count_active();
    return 0;
  }
  void push(double w, Tape& t) const {
    if constexpr (A::kLeaves > 0) {
      if (w == 0.0) a.push(0.0, t);
      else a.push(w * Op::d(av, v, k), t);
    }
  }
};

struct OpAdd { static double f(double a, double b) { return a + b; } static double dl(double, double, double) { return 1; } static double dr(double, double, double) { return 1; } };
struct OpSub { static double f(double a, double b) { return a - b; } static double dl(double, double, double) { return 1; } static double dr(double, double, double) { return -1; } };
struct OpMul { static double f(double a, double b) { return a * b; } static double dl(double, double b, double) { return b; } static double dr(double a, double, double) { return a; } };
struct OpDiv { static double f(double a, double b) { return a / b; } static double dl(double, double b, double) { return 1 / b; } static double dr(double, double b, double v) { return -v / b; } };

struct OpNeg   { static double f(double a, double) { return -a; } static double d(double, double, double) { return -1; } };
struct OpExp   { static double f(double a, double) { return std::exp(a); } static double d(double, double v, double) { return v; } };
struct OpExpm1 { static double f(double a, double) { return std::expm1(a); } static double d(double a, double, double) { return std::exp(a); } };
struct OpLog   { static double f(double a, double) { return std::log(a); } static double d(double a, double, double) { return 1 / a; } };
struct OpSqrt { static double f(double a, double) { return std::sqrt(a); } static double d(double, double v, double) { return 0.5 / v; } };
struct OpSin  { static double f(double a, double) { return std::sin(a); } static double d(double a, double, double) { return std::cos(a); } };
struct OpCos  { static double f(double a, double) { return std::cos(a); } static double d(double a, double, double) { return -std::sin(a); } };
struct OpPowK {
  static double f(double a, double k) { return std::pow(a, k); }
  static double d(double a, double, double k) { return k == 0.0 ? 0.0 : k * std::pow(a, k - 1.0); }
};
struct OpMaxK { static double f(double a, double k) { return a > k ? a : k; } static double d(double a, double, double k) { return a > k ? 1.0 : 0.0; } };
struct OpAbs  { static double f(double a, double) { return std::fabs(a); } static double d(double a, double, double) { return a >= 0 ? 1.0 : -1.0; } };
struct OpNcdf {
  static constexpr double kInvSqrt2 = 1.0 / std::numbers::sqrt2;
  static constexpr double kInvSqrt2Pi = std::numbers::inv_sqrtpi * kInvSqrt2;
  static double f(double a, double) { return 0.5 * std::erfc(-a * kInvSqrt2); }
  static double d(double a, double, double) { return kInvSqrt2Pi * std::exp(-0.5 * a * a); }
};

#define QC_AAD_BINOP(OP, NAME)                                                                       \
  template <class A, class B>                                                                        \
  inline Bin<A, B, NAME> operator OP(const Expr<A>& a, const Expr<B>& b) { return {a.self(), b.self()}; } \
  template <class A>                                                                                 \
  inline Bin<A, Const, NAME> operator OP(const Expr<A>& a, double b) { return {a.self(), Const(b)}; }   \
  template <class B>                                                                                 \
  inline Bin<Const, B, NAME> operator OP(double a, const Expr<B>& b) { return {Const(a), b.self()}; }
QC_AAD_BINOP(+, OpAdd)
QC_AAD_BINOP(-, OpSub)
QC_AAD_BINOP(*, OpMul)
QC_AAD_BINOP(/, OpDiv)
#undef QC_AAD_BINOP

template <class A> inline Un<A, OpNeg> operator-(const Expr<A>& a) { return {a.self()}; }
template <class A> inline Un<A, OpExp> exp(const Expr<A>& a) { return {a.self()}; }
template <class A> inline Un<A, OpExpm1> expm1(const Expr<A>& a) { return {a.self()}; }
template <class A> inline Un<A, OpLog> log(const Expr<A>& a) { return {a.self()}; }
template <class A> inline Un<A, OpSqrt> sqrt(const Expr<A>& a) { return {a.self()}; }
template <class A> inline Un<A, OpSin> sin(const Expr<A>& a) { return {a.self()}; }
template <class A> inline Un<A, OpCos> cos(const Expr<A>& a) { return {a.self()}; }
template <class A> inline Un<A, OpAbs> abs(const Expr<A>& a) { return {a.self()}; }
template <class A> inline Un<A, OpNcdf> ncdf(const Expr<A>& a) { return {a.self()}; }
template <class A> inline Un<A, OpPowK> pow(const Expr<A>& a, double k) { return {a.self(), k}; }
template <class A> inline Un<A, OpMaxK> max(const Expr<A>& a, double k) { return {a.self(), k}; }
template <class A> inline Un<A, OpMaxK> max(double k, const Expr<A>& a) { return {a.self(), k}; }
template <class A> inline double value(const Expr<A>& a) { return a.self().value(); }
inline double value(double a) { return a; }

template <class E> AD& AD::operator+=(const Expr<E>& e) { return *this = *this + e; }
template <class E> AD& AD::operator-=(const Expr<E>& e) { return *this = *this - e; }
template <class E> AD& AD::operator*=(const Expr<E>& e) { return *this = *this * e; }
template <class E> AD& AD::operator/=(const Expr<E>& e) { return *this = *this / e; }
inline AD& AD::operator+=(double x) { return *this = *this + x; }
inline AD& AD::operator-=(double x) { return *this = *this - x; }
inline AD& AD::operator*=(double x) { return *this = *this * x; }
inline AD& AD::operator/=(double x) { return *this = *this / x; }

template <class A, class B> inline bool operator<(const Expr<A>& a, const Expr<B>& b) { return value(a) < value(b); }
template <class A, class B> inline bool operator>(const Expr<A>& a, const Expr<B>& b) { return value(a) > value(b); }
template <class A> inline bool operator<(const Expr<A>& a, double b) { return value(a) < b; }
template <class A> inline bool operator>(const Expr<A>& a, double b) { return value(a) > b; }

// ---- operation-level reference type (with full tape-instance & node-identity checks) ----
namespace naive {
struct Var {
  double v = 0;
  Tape::Node n = Tape::kPassive;
  std::uintptr_t owner_addr = 0;
  uint64_t tape_uid = 0;
  uint64_t id = 0;
  Var() = default;
  Var(double x) : v(x) {}  // NOLINT
  void make_input() {
    Tape* t = Tape::active();
    if (!t) throw std::logic_error("aad::naive: make_input() requires an active Tape");
    n = t->new_input();
    owner_addr = reinterpret_cast<std::uintptr_t>(t);
    tape_uid = t->uid();
    id = t->node_id(n);
  }
  static void check_live(const Var& a, const Tape& t) {
    if (a.n != Tape::kPassive &&
        (a.owner_addr != reinterpret_cast<std::uintptr_t>(&t) || a.tape_uid != t.uid() || !t.is_live(a.n, a.id)))
      throw std::logic_error("aad::naive: variable belongs to a foreign, destroyed, rewound, or cleared Tape");
  }
  bool active() const { return n != Tape::kPassive; }
  void require_live_if_active() const {
    if (n == Tape::kPassive) return;
    check_live(*this, require_tape());
  }
  // Identity-checked adjoint access (mirrors AD::adjoint()): std::logic_error for passive,
  // foreign-tape, destroyed, rewound, cleared, reused-slot handles or when no tape is active.
  double& adjoint() const {
    Tape* t = Tape::active();
    if (n == Tape::kPassive || !t || owner_addr != reinterpret_cast<std::uintptr_t>(t) ||
        tape_uid != t->uid() || !t->is_live(n, id))
      throw std::logic_error("aad::naive: adjoint() called on passive, foreign-tape, destroyed, or invalidated handle");
    return t->adjoint(n, id);
  }
  // Fail closed: active operands require an active Tape (never silently become passive).
  static Tape& require_tape() {
    Tape* t = Tape::active();
    if (!t)
      throw std::logic_error("aad::naive: active variable used with no active Tape (ended UseTape scope or destroyed Tape)");
    return *t;
  }
  static Var unary(double v, const Var& a, double da) {
    Var r(v);
    if (a.n == Tape::kPassive) return r;
    Tape* t = &require_tape();
    check_live(a, *t);
    t->require_no_uncommitted();
    Tape::check_representable_append(t->nodes(), 1, t->entries(), 1, t->max_nodes(), t->max_entries());
    const size_t open = t->open_size();
    try {
      t->push(a.n, da);
      r.n = t->end_node();
      r.owner_addr = reinterpret_cast<std::uintptr_t>(t);
      r.tape_uid = t->uid();
      r.id = t->node_id(r.n);
    } catch (...) {
      t->abandon(open);
      throw;
    }
    return r;
  }
  static Var binary(double v, const Var& a, double da, const Var& b, double db) {
    Var r(v);
    if (a.n == Tape::kPassive && b.n == Tape::kPassive) return r;
    Tape* t = &require_tape();
    check_live(a, *t);
    check_live(b, *t);
    const size_t n_act = size_t(a.n != Tape::kPassive) + size_t(b.n != Tape::kPassive);
    t->require_no_uncommitted();
    Tape::check_representable_append(t->nodes(), 1, t->entries(), n_act, t->max_nodes(), t->max_entries());
    const size_t open = t->open_size();
    try {
      if (a.n != Tape::kPassive) t->push(a.n, da);
      if (b.n != Tape::kPassive) t->push(b.n, db);
      r.n = t->end_node();
      r.owner_addr = reinterpret_cast<std::uintptr_t>(t);
      r.tape_uid = t->uid();
      r.id = t->node_id(r.n);
    } catch (...) {
      t->abandon(open);
      throw;
    }
    return r;
  }
};
inline Var operator+(const Var& a, const Var& b) { return Var::binary(a.v + b.v, a, 1, b, 1); }
inline Var operator-(const Var& a, const Var& b) { return Var::binary(a.v - b.v, a, 1, b, -1); }
inline Var operator*(const Var& a, const Var& b) { return Var::binary(a.v * b.v, a, b.v, b, a.v); }
inline Var operator/(const Var& a, const Var& b) { const double q = a.v / b.v; return Var::binary(q, a, 1 / b.v, b, -q / b.v); }
inline Var operator-(const Var& a) { return Var::unary(-a.v, a, -1); }
inline Var exp(const Var& a) { const double e = std::exp(a.v); return Var::unary(e, a, e); }
inline Var expm1(const Var& a) { return Var::unary(std::expm1(a.v), a, std::exp(a.v)); }
inline Var log(const Var& a) { return Var::unary(std::log(a.v), a, 1 / a.v); }
inline Var sqrt(const Var& a) { const double s = std::sqrt(a.v); return Var::unary(s, a, 0.5 / s); }
inline Var max(const Var& a, double k) {
  if (a.v > k) return Var::unary(a.v, a, 1.0);
  if (a.n != Tape::kPassive) Var::check_live(a, Var::require_tape());
  return Var(k);
}
inline Var& operator+=(Var& a, const Var& b) { return a = a + b; }
inline double value(const Var& a) { return a.v; }
}  // namespace naive

inline void require_live_if_active(double) {}
inline void require_live_if_active(const AD& a) { a.require_live_if_active(); }
inline void require_live_if_active(const naive::Var& a) { a.require_live_if_active(); }

inline uint64_t handle_id(double) { return 0ull; }
inline uint64_t handle_id(const AD& a) { return a.id(); }
inline uint64_t handle_id(const naive::Var& a) { return a.id; }

inline bool is_live_on_active(double) { return true; }
inline bool is_live_on_active(const AD& a) {
  if (!a.active()) return true;
  const Tape* t = Tape::active();
  return t != nullptr && a.owner_addr() == reinterpret_cast<std::uintptr_t>(t) &&
         a.tape_uid() == t->uid() && t->is_live(a.node(), a.id());
}
inline bool is_live_on_active(const naive::Var& a) {
  if (!a.active()) return true;
  const Tape* t = Tape::active();
  return t != nullptr && a.owner_addr == reinterpret_cast<std::uintptr_t>(t) &&
         a.tape_uid == t->uid() && t->is_live(a.n, a.id);
}

}  // namespace qc::aad
