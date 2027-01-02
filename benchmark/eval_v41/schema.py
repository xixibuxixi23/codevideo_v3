"""CodeVideo-Eval v4 schema, CVS = 100*G*A*P scoring, DAG dependency gating, and statistical aggregation."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any

BACKEND_VERSION = "4.1.0"
SCHEMA_VERSION = "codevideo-eval-v4.1"


def ramp_lower_better(err: float, tau0: float, tau_pass: float) -> float:
    """Linear tolerance ramp when lower error is better (err <= tau_pass -> 1.0, err >= tau0 -> 0.0)."""
    if not math.isfinite(err):
        return 0.0
    if err <= tau_pass:
        return 1.0
    if err >= tau0 or tau0 <= tau_pass:
        return 0.0
    return max(0.0, min(1.0, (tau0 - err) / (tau0 - tau_pass)))


def ramp_higher_better(val: float, tau0: float, tau_pass: float) -> float:
    """Linear tolerance ramp when higher value is better (val >= tau_pass -> 1.0, val <= tau0 -> 0.0)."""
    if not math.isfinite(val):
        return 0.0
    if val >= tau_pass:
        return 1.0
    if val <= tau0 or tau_pass <= tau0:
        return 0.0
    return max(0.0, min(1.0, (val - tau0) / (tau_pass - tau0)))


def map_clause_role(raw_role: str) -> str:
    """Map blueprint clause_role into v4.1 role {'goal', 'guard', 'aux'}.
    Separates mandatory preservation/technical-integrity guards from optional aesthetic/visual craft ('aux').
    """
    r = (raw_role or "").strip().lower()
    if r in ("user_goal", "goal"):
        return "goal"
    if r in ("quality_aux", "aux", "craft_aux", "visual_craft"):
        return "aux"
    return "guard"  # preservation_guard, craft (technical integrity) -> guard


def map_default_channel(declared_tier: str) -> str:
    if declared_tier in ("L1_Directly_Verifiable", "L1_Proxy"):
        return "P"
    return "V"


@dataclass
class CheckResult:
    cid: str
    role: str                    # "goal" | "guard"
    level: str                   # "core" | "detail"
    channel: str                 # "S" | "P" | "V"
    req_group: str               # parent requirement group for budget splitting
    z: float | str               # float in [0.0, 1.0] or "U"
    declared_tier: str
    actual_backend: str
    backend_version: str = BACKEND_VERSION
    parents: list[str] = field(default_factory=list)
    turn_id: int = 1
    metrics: dict[str, Any] = field(default_factory=dict)
    evidence_dependencies: list[str] = field(default_factory=list)
    note: str = ""
    # Populated after DAG dependency gating
    z_gated: float | str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        z_eff = self.z_gated if self.z_gated is not None else self.z
        if isinstance(z_eff, (int, float)):
            d["passed"] = bool(float(z_eff) >= 1.0 - 1e-9)
        else:
            d["passed"] = "U"
        return d


def pack_check(
    req: dict[str, Any],
    channel: str,
    backend: str,
    z: float | int | str,
    metrics: dict[str, Any] | None = None,
    note: str = "",
    deps: list[str] | None = None,
    parents: list[str] | None = None,
    req_group: str | None = None,
) -> CheckResult:
    z_val: float | str = "U" if z == "U" else max(0.0, min(1.0, float(z)))
    cid = str(req["cid"])
    return CheckResult(
        cid=cid,
        role=map_clause_role(req.get("clause_role", "user_goal")),
        level="core" if req.get("is_core", True) else "detail",
        channel=channel,
        req_group=req_group or cid,
        z=z_val,
        declared_tier=str(req.get("evidence_tier", "L1_Directly_Verifiable")),
        actual_backend=backend,
        parents=list(parents or req.get("parents") or []),
        turn_id=int(req.get("turn_id") or 1),
        metrics=dict(metrics or {}),
        evidence_dependencies=list(deps if deps is not None else (req.get("evidence_dependencies") or [])),
        note=note,
    )


def apply_dependency_gating(checks: dict[str, CheckResult]) -> None:
    """Apply DAG dependency gating in-place:
    tilde_z_c = z_c * prod_{p in Pa(c)} 1[tilde_z_p == 1].
    If any parent is 0 (or < 1.0), tilde_z_c = 0.0.
    If no parent failed but any parent is 'U', tilde_z_c = 'U' (unless z_c itself is already 0.0).
    """
    memo: dict[str, float | str] = {}
    visiting: set[str] = set()

    def _resolve(cid: str) -> float | str:
        if cid in memo:
            return memo[cid]
        if cid in visiting or cid not in checks:
            return "U"
        visiting.add(cid)
        ck = checks[cid]
        z_raw = ck.z
        parent_u = False
        for pid in ck.parents:
            if pid not in checks:
                continue
            pz = _resolve(pid)
            if isinstance(pz, (int, float)):
                if float(pz) < 1.0 - 1e-9:
                    memo[cid] = 0.0
                    visiting.discard(cid)
                    return 0.0
            else:
                parent_u = True
        if parent_u:
            res: float | str = 0.0 if (isinstance(z_raw, (int, float)) and float(z_raw) <= 1e-9) else "U"
        else:
            res = z_raw
        memo[cid] = res
        visiting.discard(cid)
        return res

    for cid in checks:
        checks[cid].z_gated = _resolve(cid)


def _compute_single_scope_cvs(
    gate0_ok: bool,
    checks_list: list[CheckResult],
    w_core: float = 2.0,
    w_detail: float = 1.0,
) -> dict[str, Any]:
    if not gate0_ok:
        return {
            "delivered": 0,
            "resolved_lo": 0,
            "resolved_hi": 0,
            "A_lo": 0.0,
            "A_hi": 0.0,
            "P_lo": 0.0,
            "P_hi": 0.0,
            "cvs_lo": 0.0,
            "cvs_hi": 0.0,
            "u_rate": 0.0,
            "n_checks": len(checks_list),
            "n_u": 0,
            "core_total": sum(1 for c in checks_list if c.level == "core"),
            "core_pass": 0,
            "core_fail": sum(1 for c in checks_list if c.level == "core"),
            "core_u": 0,
        }

    # Split requirement budget equally among sub-checks sharing (role, req_group)
    group_counts: dict[tuple[str, str], int] = {}
    group_level: dict[tuple[str, str], str] = {}
    for c in checks_list:
        gk = (c.role, c.req_group)
        group_counts[gk] = group_counts.get(gk, 0) + 1
        if gk not in group_level or c.level == "core":
            group_level[gk] = c.level

    def _agg_role(role: str) -> tuple[float, float]:
        num_lo = num_hi = den = 0.0
        for c in checks_list:
            if c.role != role:
                continue
            gk = (c.role, c.req_group)
            w_grp = w_core if group_level[gk] == "core" else w_detail
            w = w_grp / max(1, group_counts[gk])
            den += w
            z = c.z_gated if c.z_gated is not None else c.z
            if isinstance(z, (int, float)):
                zf = float(z)
                num_lo += w * zf
                num_hi += w * zf
            else:
                # U: lo counts as 0, hi counts as 1
                num_hi += w * 1.0
        if den <= 0.0:
            # Should not happen once universal craft guards exist; default neutral 1.0 for guard, 0.0 for goal
            return (1.0, 1.0) if role == "guard" else (0.0, 0.0)
        return (num_lo / den, num_hi / den)

    a_lo, a_hi = _agg_role("goal")
    p_lo, p_hi = _agg_role("guard")
    # Also decompose P into task-specific preservation (P_task) vs universal technical integrity (I_tech)
    def _agg_subset(sub_checks: list[CheckResult]) -> tuple[float | None, float | None]:
        if not sub_checks:
            return None, None
        num_lo = num_hi = den = 0.0
        for c in sub_checks:
            gk = (c.role, c.req_group)
            w_grp = w_core if group_level.get(gk, c.level) == "core" else w_detail
            w = w_grp / max(1, group_counts.get(gk, 1))
            den += w
            z = c.z_gated if c.z_gated is not None else c.z
            if isinstance(z, (int, float)):
                num_lo += w * float(z)
                num_hi += w * float(z)
            else:
                num_hi += w * 1.0
        return (round(num_lo / den, 4), round(num_hi / den, 4)) if den > 0 else (None, None)

    p_task_lo, p_task_hi = _agg_subset([c for c in checks_list if c.role == "guard" and c.req_group != "CRAFT"])
    i_tech_lo, i_tech_hi = _agg_subset([c for c in checks_list if c.role == "guard" and c.req_group == "CRAFT"])
    aux_lo, aux_hi = _agg_subset([c for c in checks_list if c.role == "aux"])

    cvs_lo = 100.0 * a_lo * p_lo
    cvs_hi = 100.0 * a_hi * p_hi

    # Mandatory core checks exclude optional 'aux' (subjective visual craft / quality_aux)
    core_checks = [c for c in checks_list if c.level == "core" and c.role != "aux"]
    core_pass = core_fail = core_u = 0
    for c in core_checks:
        z = c.z_gated if c.z_gated is not None else c.z
        if isinstance(z, (int, float)):
            if float(z) >= 1.0 - 1e-9:
                core_pass += 1
            else:
                core_fail += 1
        else:
            core_u += 1

    n_u = sum(1 for c in checks_list if c.role != "aux" and (c.z_gated if c.z_gated is not None else c.z) == "U")
    n_non_aux = sum(1 for c in checks_list if c.role != "aux")
    resolved_lo = 1 if (core_checks and core_fail == 0 and core_u == 0) else 0
    resolved_hi = 1 if (core_checks and core_fail == 0) else 0

    return {
        "delivered": 1,
        "resolved_lo": resolved_lo,
        "resolved_hi": resolved_hi,
        "A_lo": round(a_lo, 4),
        "A_hi": round(a_hi, 4),
        "P_lo": round(p_lo, 4),
        "P_hi": round(p_hi, 4),
        "P_task_lo": p_task_lo,
        "P_task_hi": p_task_hi,
        "I_tech_lo": i_tech_lo,
        "I_tech_hi": i_tech_hi,
        "aux_lo": aux_lo,
        "aux_hi": aux_hi,
        "cvs_lo": round(cvs_lo, 2),
        "cvs_hi": round(cvs_hi, 2),
        "u_rate": round(n_u / max(1, n_non_aux), 4),
        "n_checks": len(checks_list),
        "n_u": n_u,
        "core_total": len(core_checks),
        "core_pass": core_pass,
        "core_fail": core_fail,
        "core_u": core_u,
    }


def compute_task_summary(
    gate0_ok: bool,
    checks: dict[str, CheckResult],
    num_turns: int = 1,
    is_inplace_multiturn: bool = False,
) -> dict[str, Any]:
    """Compute v4.1 task summary (Strict Resolved [lo, hi] + CVS = 100*G*A*P + 1:1/2:1/3:1 both bounds)."""
    apply_dependency_gating(checks)
    all_list = list(checks.values())

    if is_inplace_multiturn and num_turns > 1:
        # Enforce ALL scheduled turns 1..num_turns (never silently omit a missing turn scope!)
        craft_checks = [c for c in all_list if c.req_group in ("CRAFT", "CRAFT_AUX")]
        by_turn: dict[int, dict[str, Any]] = {}
        turn_ids = list(range(1, num_turns + 1))
        for ti in turn_ids:
            t_checks = [c for c in all_list if c.req_group not in ("CRAFT", "CRAFT_AUX") and c.turn_id == ti] + craft_checks
            by_turn[ti] = _compute_single_scope_cvs(gate0_ok, t_checks, w_core=2.0, w_detail=1.0)
        base = _compute_single_scope_cvs(gate0_ok, all_list, w_core=2.0, w_detail=1.0)
        if gate0_ok:
            base["cvs_lo"] = round(sum(v["cvs_lo"] for v in by_turn.values()) / len(by_turn), 2)
            base["cvs_hi"] = round(sum(v["cvs_hi"] for v in by_turn.values()) / len(by_turn), 2)
            base["A_lo"] = round(sum(v["A_lo"] for v in by_turn.values()) / len(by_turn), 4)
            base["A_hi"] = round(sum(v["A_hi"] for v in by_turn.values()) / len(by_turn), 4)
            base["P_lo"] = round(sum(v["P_lo"] for v in by_turn.values()) / len(by_turn), 4)
            base["P_hi"] = round(sum(v["P_hi"] for v in by_turn.values()) / len(by_turn), 4)
            base["resolved_lo"] = 1 if all(v["resolved_lo"] == 1 for v in by_turn.values()) else 0
            base["resolved_hi"] = 1 if all(v["resolved_hi"] == 1 for v in by_turn.values()) else 0
        base["by_turn"] = by_turn
        s11 = [_compute_single_scope_cvs(gate0_ok, [c for c in all_list if c.req_group not in ("CRAFT", "CRAFT_AUX") and c.turn_id == ti] + craft_checks, 1.0, 1.0) for ti in turn_ids]
        s31 = [_compute_single_scope_cvs(gate0_ok, [c for c in all_list if c.req_group not in ("CRAFT", "CRAFT_AUX") and c.turn_id == ti] + craft_checks, 3.0, 1.0) for ti in turn_ids]
        base["cvs_lo_w11"] = round(sum(x["cvs_lo"] for x in s11) / len(s11), 2)
        base["cvs_hi_w11"] = round(sum(x["cvs_hi"] for x in s11) / len(s11), 2)
        base["cvs_lo_w31"] = round(sum(x["cvs_lo"] for x in s31) / len(s31), 2)
        base["cvs_hi_w31"] = round(sum(x["cvs_hi"] for x in s31) / len(s31), 2)
        return base

    base = _compute_single_scope_cvs(gate0_ok, all_list, w_core=2.0, w_detail=1.0)
    b11 = _compute_single_scope_cvs(gate0_ok, all_list, w_core=1.0, w_detail=1.0)
    b31 = _compute_single_scope_cvs(gate0_ok, all_list, w_core=3.0, w_detail=1.0)
    base["cvs_lo_w11"] = b11["cvs_lo"]
    base["cvs_hi_w11"] = b11["cvs_hi"]
    base["cvs_lo_w31"] = b31["cvs_lo"]
    base["cvs_hi_w31"] = b31["cvs_hi"]
    return base


def mean_se(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    if n == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in vals) / (n - 1)
    return m, math.sqrt(var / n)


def aggregate_model_summaries(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-task v4.1 summaries into equal-group macro-averaged + micro leaderboard stats."""
    n = len(entries)
    if n == 0:
        return {"n_tasks": 0}
    cvs_lo = [float(e["summary"]["cvs_lo"]) for e in entries]
    cvs_hi = [float(e["summary"]["cvs_hi"]) for e in entries]
    cvs_lo_11 = [float(e["summary"].get("cvs_lo_w11", e["summary"]["cvs_lo"])) for e in entries]
    cvs_hi_11 = [float(e["summary"].get("cvs_hi_w11", e["summary"]["cvs_hi"])) for e in entries]
    cvs_lo_31 = [float(e["summary"].get("cvs_lo_w31", e["summary"]["cvs_lo"])) for e in entries]
    cvs_hi_31 = [float(e["summary"].get("cvs_hi_w31", e["summary"]["cvs_hi"])) for e in entries]
    a_lo = [100.0 * float(e["summary"]["A_lo"]) for e in entries]
    p_lo = [100.0 * float(e["summary"]["P_lo"]) for e in entries]
    deliv = [100.0 * int(e["summary"]["delivered"]) for e in entries]
    res_lo = [100.0 * int(e["summary"]["resolved_lo"]) for e in entries]
    res_hi = [100.0 * int(e["summary"]["resolved_hi"]) for e in entries]
    u_rates = [100.0 * float(e["summary"]["u_rate"]) for e in entries]
    aux_vals = [100.0 * float(e["summary"]["aux_lo"]) for e in entries if e["summary"].get("aux_lo") is not None]
    costs = [float(e.get("cost_usd") or 0.0) for e in entries]

    # True equal 9-group macro-average
    groups: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        g = str(e.get("group") or (e.get("task_id") or "?")[0])
        groups.setdefault(g, []).append(e)

    by_group: dict[str, dict[str, Any]] = {}
    for g, glist in sorted(groups.items()):
        ng = len(glist)
        by_group[g] = {
            "n": ng,
            "delivered_pct": round(100.0 * sum(int(x["summary"]["delivered"]) for x in glist) / ng, 2),
            "resolved_lo_pct": round(100.0 * sum(int(x["summary"]["resolved_lo"]) for x in glist) / ng, 2),
            "resolved_hi_pct": round(100.0 * sum(int(x["summary"]["resolved_hi"]) for x in glist) / ng, 2),
            "cvs_lo_mean": round(sum(float(x["summary"]["cvs_lo"]) for x in glist) / ng, 2),
            "cvs_hi_mean": round(sum(float(x["summary"]["cvs_hi"]) for x in glist) / ng, 2),
            "cvs_lo_w11": round(sum(float(x["summary"].get("cvs_lo_w11", x["summary"]["cvs_lo"])) for x in glist) / ng, 2),
            "cvs_hi_w11": round(sum(float(x["summary"].get("cvs_hi_w11", x["summary"]["cvs_hi"])) for x in glist) / ng, 2),
            "cvs_lo_w31": round(sum(float(x["summary"].get("cvs_lo_w31", x["summary"]["cvs_lo"])) for x in glist) / ng, 2),
            "cvs_hi_w31": round(sum(float(x["summary"].get("cvs_hi_w31", x["summary"]["cvs_hi"])) for x in glist) / ng, 2),
            "A_pct": round(100.0 * sum(float(x["summary"]["A_lo"]) for x in glist) / ng, 2),
            "P_pct": round(100.0 * sum(float(x["summary"]["P_lo"]) for x in glist) / ng, 2),
        }

    ng_tot = max(1, len(by_group))
    macro_res_lo = sum(v["resolved_lo_pct"] for v in by_group.values()) / ng_tot
    macro_res_hi = sum(v["resolved_hi_pct"] for v in by_group.values()) / ng_tot
    macro_cvs_lo = sum(v["cvs_lo_mean"] for v in by_group.values()) / ng_tot
    macro_cvs_hi = sum(v["cvs_hi_mean"] for v in by_group.values()) / ng_tot
    macro_cvs_lo_w11 = sum(v["cvs_lo_w11"] for v in by_group.values()) / ng_tot
    macro_cvs_hi_w11 = sum(v["cvs_hi_w11"] for v in by_group.values()) / ng_tot
    macro_cvs_lo_w31 = sum(v["cvs_lo_w31"] for v in by_group.values()) / ng_tot
    macro_cvs_hi_w31 = sum(v["cvs_hi_w31"] for v in by_group.values()) / ng_tot
    macro_deliv = sum(v["delivered_pct"] for v in by_group.values()) / ng_tot

    m_cvs, se_cvs = mean_se(cvs_lo)
    m_cvs_hi, _ = mean_se(cvs_hi)
    m_a, se_a = mean_se(a_lo)
    m_p, se_p = mean_se(p_lo)
    m_del, se_del = mean_se(deliv)
    m_res_lo, se_res_lo = mean_se(res_lo)
    m_res_hi, _ = mean_se(res_hi)
    m_u, _ = mean_se(u_rates)
    tot_cost = sum(costs)
    n_resolved = sum(int(e["summary"]["resolved_lo"]) for e in entries)

    return {
        "n_tasks": n,
        "n_groups": len(by_group),
        "macro_resolved_lo_pct": round(macro_res_lo, 2),
        "macro_resolved_hi_pct": round(macro_res_hi, 2),
        "macro_cvs_lo_mean": round(macro_cvs_lo, 2),
        "macro_cvs_hi_mean": round(macro_cvs_hi, 2),
        "macro_cvs_lo_w11": round(macro_cvs_lo_w11, 2),
        "macro_cvs_hi_w11": round(macro_cvs_hi_w11, 2),
        "macro_cvs_lo_w31": round(macro_cvs_lo_w31, 2),
        "macro_cvs_hi_w31": round(macro_cvs_hi_w31, 2),
        "macro_delivered_pct": round(macro_deliv, 2),
        "cvs_lo_mean": round(m_cvs, 2),
        "cvs_lo_se": round(se_cvs, 2),
        "cvs_hi_mean": round(m_cvs_hi, 2),
        "cvs_lo_w11_mean": round(sum(cvs_lo_11) / n, 2),
        "cvs_hi_w11_mean": round(sum(cvs_hi_11) / n, 2),
        "cvs_lo_w31_mean": round(sum(cvs_lo_31) / n, 2),
        "cvs_hi_w31_mean": round(sum(cvs_hi_31) / n, 2),
        "A_pct_mean": round(m_a, 2),
        "A_pct_se": round(se_a, 2),
        "P_pct_mean": round(m_p, 2),
        "P_pct_se": round(se_p, 2),
        "aux_craft_pct_mean": round(sum(aux_vals) / len(aux_vals), 2) if aux_vals else None,
        "delivered_pct": round(m_del, 2),
        "delivered_se": round(se_del, 2),
        "resolved_lo_pct": round(m_res_lo, 2),
        "resolved_lo_se": round(se_res_lo, 2),
        "resolved_hi_pct": round(m_res_hi, 2),
        "u_rate_pct": round(m_u, 2),
        "total_cost_usd": round(tot_cost, 2),
        "mean_cost_usd": round(tot_cost / n, 2),
        "cost_per_resolved_usd": round(tot_cost / n_resolved, 2) if n_resolved > 0 else None,
        "n_resolved": n_resolved,
        "by_group": by_group,
    }


def paired_diff_summaries(entries_a: dict[str, dict[str, Any]], entries_b: dict[str, dict[str, Any]]) -> dict[str, Any]:
    common = sorted(set(entries_a.keys()) & set(entries_b.keys()))
    if not common:
        return {"n_common": 0}
    d_cvs = [float(entries_a[t]["summary"]["cvs_lo"]) - float(entries_b[t]["summary"]["cvs_lo"]) for t in common]
    d_res = [100.0 * (int(entries_a[t]["summary"]["resolved_lo"]) - int(entries_b[t]["summary"]["resolved_lo"])) for t in common]
    m_c, se_c = mean_se(d_cvs)
    m_r, se_r = mean_se(d_res)
    return {
        "n_common": len(common),
        "delta_cvs_lo_mean": round(m_c, 2),
        "delta_cvs_lo_se": round(se_c, 2),
        "delta_resolved_lo_pct_mean": round(m_r, 2),
        "delta_resolved_lo_pct_se": round(se_r, 2),
    }
