// SPDX-License-Identifier: MIT OR Apache-2.0
// qc/ordering.hpp - fill-reducing orderings for sparse symmetric factorization.
//
// All functions return perm with perm[new] = old.
//  - natural: identity.
//  - rcm: reverse Cuthill-McKee (bandwidth reduction), George & Liu 1981.
//  - min_degree: minimum degree on the explicit elimination graph
//    (Tinney & Walker 1967; Rose 1972). Simple and exact, but each elimination
//    rebuilds neighbour sets, so it is slower than quotient-graph AMD
//    (Amestoy, Davis, Duff 1996) on very large problems.
//  - amd: approximate minimum degree on a quotient graph: elements stand for
//    eliminated cliques, degrees use the AMD upper bound, indistinguishable
//    variables merge into supervariables, and elements contained in the new
//    pivot element are absorbed. Written from the 1996 paper's description.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "qc/sparse.hpp"

namespace qc::sp {

inline std::vector<idx> natural_order(idx n) {
  std::vector<idx> p(n);
  std::iota(p.begin(), p.end(), 0);
  return p;
}

inline std::vector<idx> rcm_order(const Csc& U) {
  const auto g = adjacency(U);
  const idx n = U.n;
  std::vector<idx> order;
  order.reserve(n);
  std::vector<char> seen(n, 0);
  std::vector<idx> lvl(size_t(n), -1);
  std::vector<idx> q;
  // BFS helper returning the last level's lowest-degree node (pseudo-peripheral search);
  // resets only visited vertices so each BFS sweep and visited-state reset stay O(n + nnz)
  // even on disconnected graphs (neighbor sorting and adjacency construction sort separately).
  auto bfs_far = [&](idx s) {
    q.clear();
    q.push_back(s);
    lvl[size_t(s)] = 0;
    for (size_t h = 0; h < q.size(); ++h)
      for (idx w : g[size_t(q[h])])
        if (lvl[size_t(w)] < 0) { lvl[size_t(w)] = lvl[size_t(q[h])] + 1; q.push_back(w); }
    idx best = q.back();
    const idx ecc = lvl[size_t(q.back())];
    for (idx v : q)
      if (lvl[size_t(v)] == ecc && g[size_t(v)].size() < g[size_t(best)].size()) best = v;
    for (idx v : q) lvl[size_t(v)] = -1;
    return std::pair{best, ecc};
  };
  for (idx s0 = 0; s0 < n; ++s0) {
    if (seen[s0]) continue;
    idx s = s0;
    for (int it = 0, ecc = -1; it < 5; ++it) {  // a few sweeps to find a far node
      auto [far, e] = bfs_far(s);
      if (e <= ecc) break;
      ecc = e; s = far;
    }
    const size_t start = order.size();
    order.push_back(s);
    seen[s] = 1;
    for (size_t h = start; h < order.size(); ++h) {
      std::vector<idx> nb;
      for (idx w : g[order[h]]) if (!seen[w]) { seen[w] = 1; nb.push_back(w); }
      std::sort(nb.begin(), nb.end(), [&](idx a, idx b) { return g[a].size() < g[b].size(); });
      order.insert(order.end(), nb.begin(), nb.end());
    }
  }
  std::reverse(order.begin(), order.end());
  return order;
}

inline std::vector<idx> min_degree_order(const Csc& U) {
  auto g = adjacency(U);
  const idx n = U.n;
  std::vector<char> gone(n, 0);
  using Item = std::pair<idx, idx>;  // (degree, node)
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
  for (idx v = 0; v < n; ++v) heap.push({idx(g[v].size()), v});
  std::vector<idx> order;
  order.reserve(n);
  std::vector<idx> merged;
  while (!heap.empty()) {
    const Item top = heap.top();
    const idx d = top.first, v = top.second;
    heap.pop();
    if (gone[v] || d != idx(g[v].size())) continue;  // stale entry
    gone[v] = 1;
    order.push_back(v);
    const std::vector<idx> nb = std::move(g[v]);
    g[v].clear();
    // Eliminating v makes its neighbours a clique.
    for (idx u : nb) {
      auto& a = g[u];
      merged.clear();
      std::set_union(a.begin(), a.end(), nb.begin(), nb.end(), std::back_inserter(merged));
      merged.erase(std::remove_if(merged.begin(), merged.end(), [&](idx w) { return w == u || w == v; }),
                   merged.end());
      a.swap(merged);
      heap.push({idx(a.size()), u});
    }
  }
  return order;
}

inline std::vector<idx> amd_order(const Csc& U) {
  const idx n = U.n;
  std::vector<std::vector<idx>> A = adjacency(U);  // variable -> variables
  std::vector<idx> deg0(n);  // original degree: tie-breaker once dense rows are hidden
  for (idx i = 0; i < n; ++i) deg0[i] = idx(A[i].size());
  // Dense rows (e.g. a budget row or factor rows touching every asset) would
  // make every update touch O(n) entries. Order them last, as AMD does.
  const idx dense = std::max<idx>(16, idx(10.0 * std::sqrt(double(n))));
  std::vector<idx> dense_vars;
  {
    std::vector<char> isd(n, 0);
    for (idx i = 0; i < n; ++i) if (idx(A[i].size()) > dense) { isd[i] = 1; dense_vars.push_back(i); }
    if (!dense_vars.empty())
      for (idx i = 0; i < n; ++i) {
        if (isd[i]) { A[i].clear(); continue; }
        A[i].erase(std::remove_if(A[i].begin(), A[i].end(), [&](idx v) { return isd[v] != 0; }), A[i].end());
      }
  }
  std::vector<std::vector<idx>> E(n);              // variable -> elements
  std::vector<std::vector<idx>> Le(n);             // element  -> variables
  std::vector<std::vector<idx>> members(n);        // supervariable -> absorbed vars
  std::vector<idx> nv(n, 1), deg(n, 0), w(n, 0), wmark(n, -1), vmark(n, -1);
  using Item = std::tuple<idx, idx, idx>;  // (approx degree, original degree, var)
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
  std::vector<char> dead(n, 0), live_elem(n, 0);
  for (idx v : dense_vars) dead[v] = 1;
  for (idx i = 0; i < n; ++i) if (!dead[i]) { deg[i] = idx(A[i].size()); heap.push({deg[i], deg0[i], i}); }
  idx remaining = n - idx(dense_vars.size()), stamp = 0;
  std::vector<idx> order, Lp;
  order.reserve(n);
  auto alive = [&](idx v) { return !dead[v] && nv[v] > 0; };

  while (remaining > 0) {
    if (heap.empty()) throw std::runtime_error("amd: internal heap exhausted");
    const auto top = heap.top();
    const idx d = std::get<0>(top), p = std::get<2>(top);
    heap.pop();
    if (!alive(p) || d != deg[p]) continue;
    ++stamp;
    // New element: Lp = (A_p U all L_e for e in E_p) minus p.
    Lp.clear();
    vmark[p] = stamp;
    for (idx v : A[p]) if (alive(v) && vmark[v] != stamp) { vmark[v] = stamp; Lp.push_back(v); }
    for (idx e : E[p]) {
      if (!live_elem[e]) continue;
      for (idx v : Le[e]) if (alive(v) && vmark[v] != stamp) { vmark[v] = stamp; Lp.push_back(v); }
      live_elem[e] = 0;  // absorbed into p
      std::vector<idx>().swap(Le[e]);
    }
    dead[p] = 1;
    remaining -= nv[p];
    order.push_back(p);
    order.insert(order.end(), members[p].begin(), members[p].end());
    std::vector<idx>().swap(A[p]);
    std::vector<idx>().swap(E[p]);
    live_elem[p] = 1;
    Le[p] = Lp;
    idx nvp = 0;
    for (idx v : Lp) nvp += nv[v];

    // w[e] = weighted |L_e \ L_p| for every element touching L_p.
    for (idx i : Lp)
      for (idx e : E[i]) {
        if (!live_elem[e] || e == p) continue;
        if (wmark[e] != stamp) {
          wmark[e] = stamp;
          auto& L = Le[e];
          L.erase(std::remove_if(L.begin(), L.end(), [&](idx v) { return !alive(v); }), L.end());
          w[e] = 0;
          for (idx v : L) w[e] += nv[v];
        }
        w[e] -= nv[i];
      }

    // Update each variable in Lp: element list, pruned variable list, degree (checked int64 bounds).
    for (idx i : Lp) {
      auto& Ei = E[i];
      idx out = 0;
      int64_t ext = 0;
      for (idx e : Ei) {
        if (!live_elem[e] || e == p) continue;
        if (w[e] == 0) { live_elem[e] = 0; std::vector<idx>().swap(Le[e]); continue; }  // aggressive absorption
        Ei[out++] = e;
        ext += int64_t(w[e]);
      }
      Ei.resize(out);
      Ei.push_back(p);
      std::sort(Ei.begin(), Ei.end());
      Ei.erase(std::unique(Ei.begin(), Ei.end()), Ei.end());
      // ext may count an element absorbed later in this loop; that only loosens the bound.
      auto& Ai = A[i];
      idx ao = 0;
      int64_t adeg = 0;
      for (idx v : Ai)
        if (alive(v) && vmark[v] != stamp) { Ai[ao++] = v; adeg += int64_t(nv[v]); }
      Ai.resize(ao);
      int64_t di = adeg + int64_t(nvp - nv[i]) + ext;
      di = std::min<int64_t>({di, int64_t(deg[i]) + int64_t(nvp), int64_t(remaining - nv[i])});
      deg[i] = idx(std::max<int64_t>(di, 0));
    }

    // Supervariable detection: variables of Lp with identical E and A lists.
    std::vector<std::pair<uint64_t, idx>> h;
    h.reserve(Lp.size());
    for (idx i : Lp) {
      auto& Ei = E[i];
      Ei.erase(std::remove_if(Ei.begin(), Ei.end(), [&](idx e) { return !live_elem[e]; }), Ei.end());
      std::sort(A[i].begin(), A[i].end());
      uint64_t key = Ei.size() * 1000003ull + A[i].size();
      for (idx e : Ei) key = key * 31 + uint64_t(e);
      for (idx v : A[i]) key = key * 37 + uint64_t(v);
      h.push_back({key, i});
    }
    std::sort(h.begin(), h.end());
    for (size_t a = 0; a < h.size();) {
      size_t b = a;
      while (b < h.size() && h[b].first == h[a].first) ++b;
      for (size_t x = a; x < b; ++x) {
        const idx i = h[x].second;
        if (!alive(i)) continue;
        for (size_t y = x + 1; y < b; ++y) {
          const idx j = h[y].second;
          if (!alive(j) || E[i] != E[j] || A[i] != A[j]) continue;
          nv[i] += nv[j];
          deg[i] -= nv[j];
          nv[j] = 0;
          members[i].push_back(j);
          members[i].insert(members[i].end(), members[j].begin(), members[j].end());
          std::vector<idx>().swap(members[j]);
          std::vector<idx>().swap(A[j]);
          std::vector<idx>().swap(E[j]);
        }
      }
      a = b;
    }
    for (idx i : Lp) if (alive(i)) { deg[i] = std::max<idx>(deg[i], 0); heap.push({deg[i], deg0[i], i}); }
  }
  order.insert(order.end(), dense_vars.begin(), dense_vars.end());
  return order;
}

}  // namespace qc::sp
