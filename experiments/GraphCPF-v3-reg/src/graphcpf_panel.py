"""Registered recipes, public aliases, and paired comparisons."""
from graphcpf_history import STATIC


def stage_recipe(gamma, lr):
    return {"gamma_u": gamma, "lr_A": lr}


def recipe_key(recipe):
    return recipe["gamma_u"], recipe["lr_A"]


def panel(plan, locked):
    gamma = locked["gamma_u"]
    return {
        "locked": locked,
        **{f"gamma_{g}": stage_recipe(g, .001) for g in plan["gamma_u"]},
        **{f"lr_{tag}": stage_recipe(gamma, lr)
           for tag, lr in zip(("1e-3", "3e-4", "1e-4"), plan["learning_rates"], strict=True)},
        "rho0_lr3e4": stage_recipe(0, .0003),
        "u0_rho0_lr3e4": stage_recipe("inf", .0003),
    }


def canonical_pairs(plan, locked):
    # Panel insertion order is part of the protocol. The first alias owns a fit.
    owners = {}
    for tag, recipe in panel(plan, locked).items():
        owners.setdefault(recipe_key(recipe), tag)
    return owners


DROP = ("locked_B", "locked_C", "gamma_0_B", "gamma_0_C")
PROJECT = ("locked_B", "locked_C")


def predictions(plan, locked):
    return {*STATIC, "M_ref",
            *(f"{tag}_{branch}" for tag in panel(plan, locked) for branch in ("B", "C")),
            *(f"{tag}_drop_u" for tag in DROP),
            *(f"{tag}_d_{p}" for tag in PROJECT for p in ("parallel", "orthogonal"))}


def comparisons(new, old):
    return {
        **{f"{new}_{b} − {old}_{b}": ((1, f"{new}_{b}", f"{old}_{b}"),) for b in ("B", "C")},
        f"({new}_C − {new}_B) − ({old}_C − {old}_B)":
            ((1, f"{new}_C", f"{new}_B"), (-1, f"{old}_C", f"{old}_B")),
    }


def differences(tag, alternatives):
    return {f"{tag} − {other}": ((1, tag, other),) for other in alternatives}


ACCOUNTS = {
    "Locked model": {**differences("locked_C", ("locked_B", "M_ref", "hist_C3", "hist_C3_rho0",
                                               "hist_tuned_C", "hist_tuned_w_B_r_C")),
                     **differences("locked_B", ("M_ref",))},
    "Regularization curve": {name: terms for gamma in (.001, .01, .05, .1, .5, "inf")
                             for name, terms in comparisons(f"gamma_{gamma}", "gamma_0").items()},
    "Frozen increment": differences("gamma_inf_C", ("gamma_inf_B", "hist_C3_rho0", "hist_C3_u0", "hist_tuned_C")),
    "Learning rate": {
        name: terms for new, old in (("lr_3e-4", "lr_1e-3"), ("lr_1e-4", "lr_1e-3"),
                                     ("rho0_lr3e4", "gamma_0"), ("u0_rho0_lr3e4", "gamma_inf"))
        for name, terms in comparisons(new, old).items()
    },
    "Counterfactuals": {
        **{name: terms for tag in DROP for name, terms in differences(tag, (f"{tag}_drop_u",)).items()},
        "Locked minus gamma=0 change from dropping u, C":
            ((1, "locked_C", "locked_C_drop_u"), (-1, "gamma_0_C", "gamma_0_C_drop_u")),
        **{name: terms for tag in PROJECT for part in ("parallel", "orthogonal")
           for name, terms in differences(f"{tag}_d_{part}", (tag,)).items()},
    },
}
