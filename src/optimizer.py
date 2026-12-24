"""M5: performance-aware thread selection over P plus sequential (paper Eq. 6)."""


def select_configuration(sequential, parallel):
    """Pick the fastest correct configuration.

    sequential: measurement dict; parallel: {threads: measurement dict}.
    Returns "seq" or a thread count. Ties go to sequential.
    """
    best, best_time = "seq", sequential["median"]
    for threads, result in sorted(parallel.items()):
        if result["ok"] and result["median"] < best_time:
            best, best_time = threads, result["median"]
    return best


def confirm(selected, run_sequential, run_parallel):
    """Re-measure the choice with fresh runs; reject it if it is not really faster.

    Returns (final_choice, fresh_sequential, fresh_selected).
    """
    seq = run_sequential()
    if selected == "seq":
        return "seq", seq, seq
    fresh = run_parallel(selected)
    if fresh["ok"] and fresh["median"] < seq["median"]:
        return selected, seq, fresh
    return "seq", seq, fresh
