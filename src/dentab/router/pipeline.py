from __future__ import annotations

from ..html_utils import sanitize_table_html
from ..parsing import parse_answers
from ..prompts import (
    TQA_HTML_SYSTEM_PROMPT,
    TQA_SYSTEM_PROMPT,
    TSR_SYSTEM_PROMPT,
    TSR_USER_PROMPT,
    build_tqa_html_prompt,
    build_tqa_user_prompt,
)
from .core import (
    ALL_CATEGORIES,
    ROUTER_TARGET_CATEGORIES,
    detect_fuzzy_usage,
    deterministic_plan,
    ensure_invariants,
    exec_ops,
    extract_first_json_obj,
    heuristic_category,
    html_to_table_json,
    router_confident,
    tablejson_to_exec_table,
    veto_arithmetic_router,
)
from .prompts import PLAN_SYSTEM, REPAIR_SYSTEM, ROUTE_SYSTEM, plan_user, repair_user, route_user

DEFAULT_ROUTER_CONFIG = {
    "use_model_router": True,
    "use_model_planner": True,
    "use_model_repair": False,
    "max_repair_rounds": 1,
    "allow_fuzzy_header_override": False,
    "target_categories": sorted(ROUTER_TARGET_CATEGORIES),
    "max_new_tokens": {
        "baseline_html": 512,
        "baseline_image": 1024,
        "tsr": 4096,
        "route": 256,
        "plan": 1024,
        "repair": 512,
    },
}


def _merge_config(config):
    merged = dict(DEFAULT_ROUTER_CONFIG)
    merged["max_new_tokens"] = dict(DEFAULT_ROUTER_CONFIG["max_new_tokens"])
    if config:
        for key, value in config.items():
            if key == "max_new_tokens" and isinstance(value, dict):
                merged["max_new_tokens"].update(value)
            else:
                merged[key] = value
    return merged


def _route_questions(backend, questions, allowed_categories, config):
    allowed = allowed_categories or ALL_CATEGORIES
    if not config["use_model_router"]:
        return [heuristic_category(q) for q in questions], ""

    raw = backend.generate_text(
        ROUTE_SYSTEM,
        route_user(questions, allowed),
        int(config["max_new_tokens"]["route"]),
    )
    obj = extract_first_json_obj(raw) or {}
    categories = obj.get("categories")
    allowed_set = set(allowed)
    if not isinstance(categories, list) or len(categories) != len(questions):
        categories = ["other"] * len(questions)
    else:
        categories = [c if isinstance(c, str) and c in allowed_set else "other" for c in categories]
    categories = ["other" if veto_arithmetic_router(c, q) else c for c, q in zip(categories, questions, strict=False)]
    return categories, raw


def _plan_questions(backend, table_json, questions, categories, config):
    if not config["use_model_planner"]:
        return [[] for _ in questions], ""
    raw = backend.generate_text(
        PLAN_SYSTEM,
        plan_user(table_json, questions, categories),
        int(config["max_new_tokens"]["plan"]),
    )
    obj = extract_first_json_obj(raw) or {}
    programs = [[] for _ in questions]
    items = obj.get("programs") if isinstance(obj, dict) else None
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                idx = int(item.get("qid")) - 1
            except Exception:
                continue
            if 0 <= idx < len(programs) and isinstance(item.get("ops"), list):
                programs[idx] = [op for op in item["ops"] if isinstance(op, dict)]
    return programs, raw


def _repair_program(backend, table_json, qid, question, error, category, config):
    raw = backend.generate_text(
        REPAIR_SYSTEM,
        repair_user(table_json, qid, question, error, category),
        int(config["max_new_tokens"]["repair"]),
    )
    obj = extract_first_json_obj(raw)
    if not isinstance(obj, dict) or not isinstance(obj.get("ops"), list):
        return None, raw
    return [op for op in obj["ops"] if isinstance(op, dict)], raw


def _route_plan_execute(backend, table_html, questions, baseline, allowed_categories=None, config=None):
    config = _merge_config(config)
    categories, route_raw = _route_questions(backend, questions, allowed_categories, config)
    table_json = html_to_table_json(table_html)
    exec_table = tablejson_to_exec_table(table_json)
    programs, plan_raw = _plan_questions(backend, table_json, questions, categories, config)

    final = list(baseline)
    debug = []
    repairs = []
    targets = set(config.get("target_categories") or ROUTER_TARGET_CATEGORIES)

    for qi, question in enumerate(questions):
        qid = qi + 1
        category = categories[qi] if qi < len(categories) else heuristic_category(question)
        baseline_answer = baseline[qi] if qi < len(baseline) else ""
        record = {
            "qid": qid,
            "question": question,
            "category": category,
            "baseline": baseline_answer,
            "chosen": "baseline",
        }

        if category not in targets:
            debug.append(record)
            continue

        deterministic_ops = deterministic_plan(category, question, table_json)
        ops_source = "deterministic" if deterministic_ops else "model_plan"
        initial_ops = deterministic_ops if deterministic_ops else (programs[qi] if qi < len(programs) else [])
        ops_fixed, notes = ensure_invariants(category, initial_ops, table_json)
        record.update(
            {
                "ops_source": ops_source,
                "ops_initial": initial_ops,
                "ops_used": ops_fixed,
                "canonicalize_notes": notes,
            }
        )

        used_fuzzy = detect_fuzzy_usage(exec_table, ops_fixed)
        try:
            answer, trace = exec_ops(
                exec_table,
                ops_fixed,
                list_mode=category in {"lookup_list_by_header", "comparison_argmax_rows"},
                strict=True,
            )
            record.update({"exec_ok": True, "exec_answer": answer, "exec_trace": trace})
        except Exception as exc:
            record.update({"exec_ok": False, "exec_error": str(exc), "exec_trace": []})
            if config["use_model_repair"]:
                error = str(exc)
                for round_idx in range(1, int(config["max_repair_rounds"]) + 1):
                    repaired_ops, repair_raw = _repair_program(
                        backend, table_json, qid, question, error, category, config
                    )
                    repairs.append({"qid": qid, "round": round_idx, "raw": repair_raw, "parsed_ops": repaired_ops})
                    if not repaired_ops:
                        continue
                    fixed, repair_notes = ensure_invariants(category, repaired_ops, table_json)
                    repair_fuzzy = detect_fuzzy_usage(exec_table, fixed)
                    try:
                        answer, trace = exec_ops(
                            exec_table,
                            fixed,
                            list_mode=category in {"lookup_list_by_header", "comparison_argmax_rows"},
                            strict=True,
                        )
                        if router_confident(
                            category,
                            fixed,
                            answer,
                            trace,
                            used_fuzzy_header=repair_fuzzy,
                            allow_fuzzy_header_override=bool(config["allow_fuzzy_header_override"]),
                        ):
                            final[qi] = answer
                            record.update(
                                {
                                    "chosen": "router_repair",
                                    "repair_round": round_idx,
                                    "exec_ok": True,
                                    "exec_answer": answer,
                                    "exec_trace": trace,
                                    "ops_used": fixed,
                                    "canonicalize_notes": repair_notes,
                                }
                            )
                            break
                    except Exception as repair_exc:
                        error = str(repair_exc)
            debug.append(record)
            continue

        if router_confident(
            category,
            ops_fixed,
            record["exec_answer"],
            record["exec_trace"],
            used_fuzzy_header=used_fuzzy,
            allow_fuzzy_header_override=bool(config["allow_fuzzy_header_override"]),
        ):
            final[qi] = record["exec_answer"]
            record["chosen"] = "router"
        else:
            record["router_rejected_reason"] = {
                "used_fuzzy_header": used_fuzzy,
                "allow_fuzzy_header_override": bool(config["allow_fuzzy_header_override"]),
            }
        debug.append(record)

    return {
        "answers": final,
        "baseline_answers": baseline,
        "categories": categories,
        "table_html": table_html,
        "debug": debug,
        "repairs": repairs,
        "raw": {"route": route_raw, "plan": plan_raw},
    }


def run_router_on_html(backend, table_html, questions, allowed_categories=None, config=None):
    config = _merge_config(config)
    baseline_raw = backend.generate_text(
        TQA_HTML_SYSTEM_PROMPT,
        build_tqa_html_prompt(table_html, questions),
        int(config["max_new_tokens"]["baseline_html"]),
    )
    baseline = parse_answers(baseline_raw, len(questions))
    out = _route_plan_execute(backend, table_html, questions, baseline, allowed_categories, config)
    out["raw"]["baseline"] = baseline_raw
    out["source"] = "html"
    return out


def run_router_on_image(backend, image, questions, allowed_categories=None, config=None):
    config = _merge_config(config)
    baseline_raw = backend.generate_image(
        image,
        TQA_SYSTEM_PROMPT,
        build_tqa_user_prompt(questions),
        int(config["max_new_tokens"]["baseline_image"]),
    )
    baseline = parse_answers(baseline_raw, len(questions))
    tsr_raw = backend.generate_image(
        image,
        TSR_SYSTEM_PROMPT,
        TSR_USER_PROMPT,
        int(config["max_new_tokens"]["tsr"]),
    )
    table_html = sanitize_table_html(tsr_raw)
    out = _route_plan_execute(backend, table_html, questions, baseline, allowed_categories, config)
    out["raw"].update({"baseline": baseline_raw, "tsr": tsr_raw})
    out["source"] = "image"
    return out
