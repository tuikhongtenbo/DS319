"""Epoch-level checkpoint selection, shared by fresh and resumed training."""


def record_epoch(state, metric, max_epochs, patience):
    improved = metric["dev_accuracy"] > state["best_dev_accuracy"]
    if improved:
        state.update(best_dev_accuracy=metric["dev_accuracy"], best_epoch=metric["epoch"], bad_epochs=0)
    else:
        state["bad_epochs"] += 1
    state["completed_epochs"] = metric["epoch"]
    state["history"].append(metric)
    state["complete"] = metric["epoch"] >= max_epochs or state["bad_epochs"] >= patience
    return improved
