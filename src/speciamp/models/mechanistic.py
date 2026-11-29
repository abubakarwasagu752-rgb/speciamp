"""Physics-informed model of peptide-acid interaction at variable pH.

Why a parametric mechanistic model rather than free-form ML
-----------------------------------------------------------
The quantity of interest -- how a peptide and a weak acid interact as a
function of pH -- has very few measurements in the published record, and those
that exist are concentrated on a handful of peptides (nisin above all). A
flexible learner given a few hundred rows and fifty features will fit the
peptides rather than the mechanism.

This model instead encodes the accepted biophysics as structure and leaves only
a small number of interpretable parameters free. It can be fitted on tens of
observations rather than thousands, every parameter has units and a sign that
can be checked against the literature, and it extrapolates to pH values and
acids outside the training set because the pH dependence is derived rather than
learned.

Model
-----
FICI is defined *on the inhibition isobole*: it is the sum of fractional
inhibitory concentrations at the dose pair that just inhibits, not a sum of
dose fractions at arbitrary concentrations. An earlier version of this module
got that wrong, and the error inverted the model's pH response -- because
MIC_acid,total = MIC_HA / alpha_HA(pH) falls as pH drops, the sum of dose
fractions *rose* at low pH exactly when the acid became more potent, so the
model reported antagonism in the acidic range where the literature reports
synergy. The formulation below is on the isobole and does not have that defect.

Following Greco's interaction form on the equal-fraction ray:

    2f + gamma * f^2 = 1,     FICI = 2f

so that

    FICI = 2 * (sqrt(1 + gamma) - 1) / gamma      (-> 1 as gamma -> 0)

``gamma > 0`` is synergy (both agents needed at less than half their own MIC),
``gamma = 0`` is Loewe additivity, ``gamma < 0`` is antagonism.

The project's contribution is to make ``gamma`` a function of speciation and
peptide charge rather than a fitted constant:

    gamma = gamma_syn * s  -  gamma_ant * a

    s = alpha_HA(pH)      * Z+(pH)/Z_scale     co-action drive          [H2]
    a = phi_anion(pH)     * Z+(pH)/Z_scale     ion-pairing drive        [H1]

Both drivers are built from *intensive* quantities -- the undissociated mole
fraction, the free-anion mole fraction and the peptide's net charge -- so gamma
describes the interaction at a given chemical state and does not drift with
dose. At low pH the acid is largely undissociated and the peptide is strongly
cationic, so ``s`` is large and the model predicts synergy. At neutrality the
acid is fully dissociated, ``s`` collapses and ``a`` dominates, so the model
predicts antagonism from carboxylate ion-pairing. That crossover is derived
from the thermodynamics, not fitted, which is what lets the model extrapolate
to pH values it was never fitted at.

Only two parameters govern the interaction, so the model is fittable from a
handful of checkerboard points. Interpreting them is the point: if
``gamma_syn`` fits to zero, the co-titration hypothesis is not supported, and
that is a result worth reporting.

Note on range: on the equal-fraction ray this form caps antagonism at FICI = 2
as gamma -> -1. Combinations more antagonistic than that are reported at the
cap rather than extrapolated, and ``fici_is_saturated`` flags them.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import least_squares

logger = logging.getLogger(__name__)

# FICI interpretation thresholds.
#
# Two conventions are in use and they disagree, so both are provided rather
# than silently picking one. The previous version of this block used the
# clinical antagonism threshold of 4.0 while its comment claimed to follow the
# bacteriocin literature, which is the stricter convention.
#
#   "food"     -- bacteriocin and food-microbiology usage. Resolves the band
#                 between synergy and indifference, which matters when the
#                 question is whether an acid genuinely assists a peptide or
#                 merely fails to interfere.
#   "clinical" -- Odds (2003) and most clinical antimicrobial work. Collapses
#                 everything from 0.5 to 4.0 into a single indifferent band.
#
# Food is the default because this project is about food matrices, and a
# food-microbiology reader would otherwise find antagonism reported on a
# threshold twice as permissive as their field's.
FICI_CONVENTIONS: dict[str, tuple[tuple[float, str], ...]] = {
    # (upper bound inclusive, label), ascending; the last entry catches the rest
    "food": ((0.5, "synergy"), (0.75, "partial synergy"),
             (1.0, "additive"), (2.0, "indifference"), (np.inf, "antagonism")),
    "clinical": ((0.5, "synergy"), (4.0, "indifference"),
                 (np.inf, "antagonism")),
}
DEFAULT_FICI_CONVENTION = "food"

# Backwards-compatible aliases. These name the synergy and antagonism edges of
# the DEFAULT convention, so FICI_ANTAGONISM is now 2.0 rather than 4.0.
FICI_SYNERGY = 0.5
FICI_ANTAGONISM = 2.0

# The reachable range of FICI under this project's isobole.
#
#   FICI = 2 (sqrt(1 + gamma) - 1) / gamma,  gamma > -1
#
# is strictly decreasing in gamma, tends to 1 as gamma -> 0, and tends to 2 as
# gamma -> -1 from above. So FICI lies in the OPEN interval (0, 2): the value 2
# is a supremum that is never attained, and the solver's clip at
# gamma = -0.999999 puts the practical ceiling at about 1.998.
#
# Consequently ANTAGONISM IS UNREACHABLE BY CONSTRUCTION under either
# convention -- it needs FICI >= 2.0 (food) or > 4.0 (clinical), and neither is
# attainable. The model can express sub-additivity, meaning a FICI between 1
# and 2, but not antagonism as either convention defines it.
#
# This is a property of the equation, not an empirical result. Any report that
# no antagonism was observed must say so, or it claims as a finding something
# that was never possible to observe. tests/test_models.py pins this.
FICI_SUPREMUM = 2.0


def classify_fici(
    fici: float | np.ndarray,
    convention: str = DEFAULT_FICI_CONVENTION,
) -> np.ndarray:
    """Label FICI values according to the chosen convention.

    Parameters
    ----------
    fici
        One or more fractional inhibitory concentration indices.
    convention
        ``"food"`` (default) or ``"clinical"``; see :data:`FICI_CONVENTIONS`.

    Notes
    -----
    Labels above the sub-additive band cannot arise from this project's
    isobole; see :data:`FICI_SUPREMUM`.
    """
    if convention not in FICI_CONVENTIONS:
        raise ValueError(
            f"unknown FICI convention {convention!r}; "
            f"expected one of {sorted(FICI_CONVENTIONS)}"
        )
    f = np.asarray(fici, dtype=float)
    bands = FICI_CONVENTIONS[convention]
    out = np.full(f.shape, bands[-1][1], dtype=object)
    # Assign from the top down so each point keeps its lowest matching band.
    for upper, label in reversed(bands[:-1]):
        out[f <= upper] = label
    out[~np.isfinite(f)] = "undefined"
    return out


@dataclass
class MechanisticParams:
    """Free parameters, all with physical units and an expected sign."""

    log10_mic_p_ref: float = 1.0   # log10 MIC of the peptide at the reference charge
    alpha: float = 0.3             # decades of MIC per unit peptide charge; >0 expected
    log10_mic_ha: float = -2.0     # log10 MIC of undissociated acid, mol/L
    gamma_syn: float = 0.0         # co-action strength; >0 = synergy
    gamma_ant: float = 0.0         # ion-pairing strength; >0 = antagonism
    z_ref: float = 3.0             # reference charge for the peptide scale

    def as_vector(self, free: Sequence[str]) -> np.ndarray:
        return np.array([getattr(self, k) for k in free], dtype=float)

    def updated(self, free: Sequence[str], vec: np.ndarray) -> MechanisticParams:
        kw = {k: getattr(self, k) for k in self.__dataclass_fields__}
        kw.update(dict(zip(free, vec, strict=True)))
        return MechanisticParams(**kw)

    def summary(self) -> str:
        return (
            f"  log10 MIC_P(ref charge {self.z_ref:.1f}) = {self.log10_mic_p_ref:+.3f}\n"
            f"  alpha  (decades per charge)  = {self.alpha:+.4f}"
            f"   {'[cationicity helps]' if self.alpha > 0 else '[cationicity hurts]'}\n"
            f"  log10 MIC_HA (mol/L)         = {self.log10_mic_ha:+.3f}\n"
            f"  gamma_syn (co-action)        = {self.gamma_syn:+.4f}"
            f"   {'[synergy]' if self.gamma_syn > 1e-6 else '[no support]'}\n"
            f"  gamma_ant (ion pairing)      = {self.gamma_ant:+.4f}"
            f"   {'[antagonism]' if self.gamma_ant > 1e-6 else '[no support]'}"
        )


@dataclass
class FitResult:
    params: MechanisticParams
    success: bool
    n_obs: int
    n_free: int
    rmse_log10: float
    r2: float
    residuals: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))
    free_names: tuple[str, ...] = ()
    cov: np.ndarray | None = field(repr=False, default=None)
    message: str = ""
    at_bounds: tuple[str, ...] = ()

    def standard_errors(self) -> dict[str, float]:
        """Approximate standard errors from the Gauss-Newton covariance.

        Returns empty when the Jacobian was rank-deficient, which is itself
        diagnostic: it means the data do not identify all free parameters and
        the model is over-specified for the available measurements.
        """
        if self.cov is None:
            return {}
        se = np.sqrt(np.clip(np.diag(self.cov), 0, np.inf))
        return dict(zip(self.free_names, se.tolist(), strict=True))

    def confidence_intervals(
        self, level: float = 0.95
    ) -> dict[str, tuple[float, float]]:
        """Wald intervals from the Gauss-Newton covariance, t-distributed.

        Uses the t quantile on ``n_obs - n_free`` degrees of freedom rather
        than the normal, which matters here: a checkerboard fit may have seven
        observations and two free parameters, where t(0.975, 5) = 2.571 against
        z = 1.960, so a normal interval would be about 24% too narrow.

        These are asymptotic and assume the residuals are roughly normal in log
        space and the optimum is interior. For a parameter resting on a bound
        the interval is meaningless; :attr:`at_bounds` says which, and
        :meth:`report` suppresses those. For small samples prefer
        :meth:`MechanisticInteractionModel.bootstrap_intervals`, which makes no
        such assumption.
        """
        se = self.standard_errors()
        if not se:
            return {}
        dof = self.n_obs - self.n_free
        if dof <= 0:
            return {}
        from scipy import stats
        crit = float(stats.t.ppf(0.5 + level / 2.0, dof))
        out = {}
        for name, s in se.items():
            v = float(getattr(self.params, name))
            out[name] = (v - crit * s, v + crit * s)
        return out

    def report(self) -> str:
        lines = [
            "Mechanistic interaction model",
            "=" * 60,
            f"observations      {self.n_obs}",
            f"free parameters   {self.n_free}",
            f"RMSE (log10)      {self.rmse_log10:.4f}",
            f"R^2               {self.r2:.4f}",
            f"converged         {self.success}",
            "",
            "Fitted parameters:",
            self.params.summary(),
        ]
        se = self.standard_errors()
        if se:
            ci = self.confidence_intervals(0.95)
            dof = self.n_obs - self.n_free
            lines += ["", f"Parameter uncertainty (95% CI, t on {dof} df):"]
            for k, v in se.items():
                if k in self.at_bounds:
                    lines.append(
                        f"  {k:<20} SE {v:>9.4f}   CI not meaningful: "
                        "at a bound")
                    continue
                lo_, hi_ = ci.get(k, (float("nan"), float("nan")))
                lines.append(
                    f"  {k:<20} SE {v:>9.4f}   [{lo_:>9.4f}, {hi_:>9.4f}]")
            if dof < 10:
                lines += [
                    "",
                    f"  Only {dof} residual degrees of freedom. These Wald",
                    "  intervals are asymptotic; prefer bootstrap_intervals()",
                    "  before quoting them.",
                ]
        else:
            lines += ["", "Standard errors unavailable (rank-deficient Jacobian):",
                      "  the data do not identify all free parameters."]
        if self.at_bounds:
            interior = [p for p in self.at_bounds
                        if p not in ("gamma_syn", "gamma_ant")]
            pinned = [p for p in self.at_bounds
                      if p in ("gamma_syn", "gamma_ant")]
            if pinned:
                lines += ["", "Interaction terms pinned at zero (mechanism not "
                              "supported by these data):",
                          "  " + ", ".join(pinned)]
            if interior:
                lines += ["", "WARNING: parameters resting on a bound -- the fit "
                              "is clipped, not converged:",
                          "  " + ", ".join(interior),
                          "  Widen the bounds and refit; every other parameter "
                          "is biased until you do."]
        if self.n_obs < 4 * max(self.n_free, 1):
            lines += ["", f"WARNING: only {self.n_obs} observations for "
                          f"{self.n_free} parameters. Treat the fit as "
                          "exploratory and report the uncertainty."]
        return "\n".join(lines)


class MechanisticInteractionModel:
    """Fit and predict peptide-acid interaction from speciation and charge.

    Expects the feature columns produced by :mod:`speciamp.features.build`:
    ``acid_undissoc_M``, ``acid_free_anion_M``, ``pep_charge``, and the
    experimental concentrations of each partner.
    """

    #: Parameters fitted by default when the target is observed FICI.
    #: The MICs cancel out of FICI on the isobole, so only the two interaction
    #: strengths are identifiable from checkerboard indices -- which is why the
    #: model needs so little data. Fit the MIC parameters separately from
    #: single-agent MIC measurements via ``fit_potency`` if you need them.
    DEFAULT_FREE = ("gamma_syn", "gamma_ant")

    #: Parameters fitted when the target is single-agent potency.
    POTENCY_FREE = ("log10_mic_p_ref", "alpha", "log10_mic_ha")

    def __init__(
        self,
        params: MechanisticParams | None = None,
        free: Sequence[str] | None = None,
        charge_scale: float = 3.0,
        acid_scale: float = 0.05,
    ) -> None:
        self.params = params or MechanisticParams()
        self.free = tuple(free or self.DEFAULT_FREE)
        # Normalisation constants for the interaction drivers. Fixed rather
        # than fitted so that gamma_syn and gamma_ant stay comparable across
        # datasets and interpretable in magnitude. charge_scale = 3 is a
        # typical AMP net charge, so a driver of 1.0 means "fully undissociated
        # acid meeting a typically cationic peptide".
        self.charge_scale = charge_scale
        self.acid_scale = acid_scale
        self.fit_result: FitResult | None = None

    # -- core equations --------------------------------------------------

    def mic_peptide(self, pep_charge: np.ndarray,
                    p: MechanisticParams | None = None) -> np.ndarray:
        """MIC of the peptide alone at the given charge (same units as input)."""
        p = p or self.params
        return np.power(10.0, p.log10_mic_p_ref - p.alpha * (pep_charge - p.z_ref))

    def mic_acid_total(self, undissoc_frac: np.ndarray,
                       p: MechanisticParams | None = None) -> np.ndarray:
        """Total acid concentration needed for inhibition at a given pH.

        Diverges as the undissociated fraction goes to zero, which is the
        correct behaviour: above about two pH units over the pKa a weak acid
        cannot inhibit at any attainable concentration.
        """
        p = p or self.params
        frac = np.clip(np.asarray(undissoc_frac, dtype=float), 1e-12, 1.0)
        return np.power(10.0, p.log10_mic_ha) / frac

    def drivers(
        self,
        undissoc_frac: np.ndarray,
        free_anion_frac: np.ndarray,
        pep_charge: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The two intensive interaction drivers (s, a).

        Built from mole fractions and net charge rather than concentrations,
        so they describe the chemical state and do not drift with dose.
        Only the cationic part of the charge is used: an anionic peptide
        neither co-acts with a permeant acid nor ion-pairs with a carboxylate.
        """
        z = np.clip(np.asarray(pep_charge, dtype=float), 0.0, None) / self.charge_scale
        s = np.asarray(undissoc_frac, dtype=float) * z
        a = np.asarray(free_anion_frac, dtype=float) * z
        return s, a

    def interaction_gamma(
        self,
        undissoc_frac: np.ndarray,
        free_anion_frac: np.ndarray,
        pep_charge: np.ndarray,
        p: MechanisticParams | None = None,
    ) -> np.ndarray:
        """Greco interaction coefficient. Positive is synergy."""
        p = p or self.params
        s, a = self.drivers(undissoc_frac, free_anion_frac, pep_charge)
        return p.gamma_syn * s - p.gamma_ant * a

    @staticmethod
    def fici_from_gamma(gamma: np.ndarray) -> np.ndarray:
        """Solve 2f + gamma f^2 = 1 on the equal-fraction ray; return FICI = 2f.

        The gamma -> 0 limit is handled by series expansion rather than letting
        the closed form divide by zero.
        """
        g = np.clip(np.asarray(gamma, dtype=float), -0.999999, None)
        out = np.empty_like(g, dtype=float)
        small = np.abs(g) < 1e-8
        # FICI = 2(sqrt(1+g)-1)/g  ->  1 - g/4 + O(g^2)
        out[small] = 1.0 - g[small] / 4.0
        gs = g[~small]
        out[~small] = 2.0 * (np.sqrt(1.0 + gs) - 1.0) / gs
        return out

    def predict_fici(
        self,
        undissoc_frac: np.ndarray,
        free_anion_frac: np.ndarray,
        pep_charge: np.ndarray,
        p: MechanisticParams | None = None,
    ) -> np.ndarray:
        """Predicted FICI from the chemical state alone.

        Note what is *absent* from the signature: doses. On the isobole the
        MICs cancel out of FICI, so the interaction prediction needs only the
        speciation and the peptide's charge. Doses are still needed to predict
        whether a particular formulation inhibits -- see
        :meth:`inhibition_margin`.
        """
        gamma = self.interaction_gamma(undissoc_frac, free_anion_frac, pep_charge, p)
        return self.fici_from_gamma(gamma)

    def predict_log_fici(self, *args, **kwargs) -> np.ndarray:
        return np.log(self.predict_fici(*args, **kwargs))

    @staticmethod
    def fici_is_saturated(fici: np.ndarray, tol: float = 5e-3) -> np.ndarray:
        """Flag points sitting at the FICI = 2 antagonism cap of this ray."""
        return np.asarray(fici, dtype=float) >= 2.0 - tol

    def inhibition_margin(
        self,
        pep_conc: np.ndarray,
        acid_total_M: np.ndarray,
        undissoc_frac: np.ndarray,
        free_anion_frac: np.ndarray,
        pep_charge: np.ndarray,
        p: MechanisticParams | None = None,
    ) -> np.ndarray:
        """How far a given formulation sits from the inhibition boundary.

        Returns ``fic_P + fic_A + gamma * fic_P * fic_A``. Values >= 1 are
        predicted to inhibit; below 1 are not. This is the dose-dependent
        counterpart to :meth:`predict_fici`, and the quantity a formulator
        needs when checking a specific recipe.
        """
        p = p or self.params
        mic_p = self.mic_peptide(pep_charge, p)
        mic_a = self.mic_acid_total(undissoc_frac, p)
        fic_p = np.asarray(pep_conc, dtype=float) / np.clip(mic_p, 1e-30, None)
        fic_a = np.asarray(acid_total_M, dtype=float) / np.clip(mic_a, 1e-30, None)
        gamma = self.interaction_gamma(undissoc_frac, free_anion_frac, pep_charge, p)
        return fic_p + fic_a + gamma * fic_p * fic_a

    # -- fitting ----------------------------------------------------------

    def fit(
        self,
        df,
        y_fici: Sequence[float],
        pep_conc_col: str = "pep_conc_M",
        sample_weight: Sequence[float] | None = None,
        bounds: dict[str, tuple[float, float]] | None = None,
    ) -> FitResult:
        """Fit to observed FICI values by least squares in log space.

        Log space is correct here: FICI is a ratio, its error is multiplicative,
        and fitting in linear space would let a single antagonistic outlier
        dominate the whole fit.
        """
        required = ["acid_free_anion_M", "acid_undissoc_frac",
                    "pep_charge", "acid_total_M"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise KeyError(f"missing required columns: {missing}")

        y = np.asarray(y_fici, dtype=float)
        if np.any(y <= 0):
            raise ValueError("FICI values must be positive")
        log_y = np.log(y)
        w = (np.ones_like(y) if sample_weight is None
             else np.asarray(sample_weight, dtype=float))
        sqrt_w = np.sqrt(np.clip(w, 0, None))

        cols = {c: df[c].to_numpy(dtype=float) for c in required}
        # Free-anion MOLE FRACTION: the interaction drivers must be intensive,
        # so the anion pool is normalised by the total acid rather than used
        # as a concentration.
        anion_frac = cols["acid_free_anion_M"] / np.clip(
            cols["acid_total_M"], 1e-30, None)

        # Bounds must span the units actually in use. Peptide MICs expressed
        # in mol/L sit around 1e-6 to 1e-9, so a floor of -4 silently clips the
        # true optimum and corrupts every other parameter through the fit.
        default_bounds = {
            "log10_mic_p_ref": (-14.0, 4.0),
            "alpha": (-3.0, 3.0),
            "log10_mic_ha": (-8.0, 2.0),
            # Interaction strengths are constrained non-negative so their sign
            # is fixed by mechanism, not by the optimiser. A parameter that
            # wants to go negative instead settles at zero, which reads
            # unambiguously as "this mechanism is not supported".
            "gamma_syn": (0.0, 50.0),
            "gamma_ant": (0.0, 50.0),
            "z_ref": (-10.0, 30.0),
        }
        if bounds:
            default_bounds.update(bounds)
        lo = np.array([default_bounds[k][0] for k in self.free])
        hi = np.array([default_bounds[k][1] for k in self.free])
        x0 = np.clip(self.params.as_vector(self.free), lo + 1e-9, hi - 1e-9)

        def residual(vec: np.ndarray) -> np.ndarray:
            p = self.params.updated(self.free, vec)
            pred = self.predict_log_fici(
                cols["acid_undissoc_frac"], anion_frac, cols["pep_charge"], p,
            )
            return sqrt_w * (pred - log_y)

        sol = least_squares(residual, x0, bounds=(lo, hi), method="trf",
                            max_nfev=20000)
        self.params = self.params.updated(self.free, sol.x)

        resid = sol.fun / np.clip(sqrt_w, 1e-12, None)
        # Convert the log-space residual to a log10 RMSE for readability
        rmse = float(np.sqrt(np.mean(resid**2)) / np.log(10.0))
        ss_res = float(np.sum(resid**2))
        ss_tot = float(np.sum((log_y - log_y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        cov = None
        dof = len(y) - len(self.free)
        if dof > 0:
            try:
                _, s, vt = np.linalg.svd(sol.jac, full_matrices=False)
                keep = s > 1e-10 * s[0]
                if keep.all():
                    inv = vt.T @ np.diag(1.0 / s**2) @ vt
                    cov = inv * (ss_res / dof)
            except np.linalg.LinAlgError:
                cov = None

        # Flag any parameter resting on a bound. For gamma_* the lower bound of
        # zero is meaningful ("mechanism unsupported"); for the others it means
        # the fit was clipped and the result is not trustworthy.
        tol = 1e-6 * np.maximum(np.abs(hi - lo), 1.0)
        at_bounds = tuple(
            name for name, v, low, high, t
            in zip(self.free, sol.x, lo, hi, tol, strict=True)
            if (v - low) <= t or (high - v) <= t
        )

        self.fit_result = FitResult(
            params=self.params, success=bool(sol.success), n_obs=len(y),
            n_free=len(self.free), rmse_log10=rmse, r2=r2, residuals=resid,
            free_names=self.free, cov=cov, message=str(sol.message),
            at_bounds=at_bounds,
        )
        return self.fit_result

    def bootstrap_intervals(
        self,
        df,
        y_fici: Sequence[float],
        n_boot: int = 2000,
        level: float = 0.95,
        seed: int = 0,
        **fit_kw,
    ) -> dict[str, Any]:
        """Percentile-bootstrap intervals by resampling observations.

        Preferred over :meth:`FitResult.confidence_intervals` whenever the
        residual degrees of freedom are few, which is the usual case here: the
        curated checkerboard set has single-digit rows. Wald intervals assume
        normal residuals and an interior optimum; a bootstrap assumes neither,
        and it exposes the two failure modes that matter for this model --
        resamples that fail to converge, and resamples whose optimum lands on a
        bound, where the parameter is not identified at all.

        Returns the interval per parameter, the bootstrap median, the counts of
        failed and bound-resting resamples, and the raw draws. A high
        bound-resting fraction means the interval understates the real
        uncertainty however tight it looks, and the report says so.
        """
        import numpy as _np

        y = _np.asarray(y_fici, dtype=float)
        n = len(y)
        if n != len(df):
            raise ValueError(f"df has {len(df)} rows but {n} FICI values")
        if n < 3:
            raise ValueError("bootstrap needs at least 3 observations")

        start = self.params
        saved_result = self.fit_result
        rng = _np.random.default_rng(seed)
        draws: list[list[float]] = []
        n_failed = 0
        n_at_bounds = 0
        try:
            for _ in range(n_boot):
                idx = rng.integers(0, n, size=n)
                if len(_np.unique(idx)) < len(self.free) + 1:
                    n_failed += 1          # too few distinct rows to identify
                    continue
                self.params = start        # always restart from the same point
                try:
                    res = self.fit(df.iloc[idx], y[idx], **fit_kw)
                except Exception:          # noqa: BLE001
                    n_failed += 1
                    continue
                if not res.success:
                    n_failed += 1
                    continue
                if res.at_bounds:
                    n_at_bounds += 1
                draws.append([float(getattr(res.params, k)) for k in self.free])
        finally:
            self.params = start
            self.fit_result = saved_result

        if not draws:
            return {"intervals": {}, "n_draws": 0, "n_failed": n_failed,
                    "n_at_bounds": n_at_bounds, "level": level,
                    "note": "no bootstrap resample converged"}

        arr = _np.asarray(draws, dtype=float)
        lo_q, hi_q = 100 * (1 - level) / 2, 100 * (1 + level) / 2
        intervals = {
            name: (float(_np.percentile(arr[:, i], lo_q)),
                   float(_np.percentile(arr[:, i], hi_q)))
            for i, name in enumerate(self.free)
        }
        medians = {name: float(_np.median(arr[:, i]))
                   for i, name in enumerate(self.free)}
        return {
            "intervals": intervals,
            "median": medians,
            "n_draws": int(arr.shape[0]),
            "n_requested": int(n_boot),
            "n_failed": int(n_failed),
            "n_at_bounds": int(n_at_bounds),
            "frac_at_bounds": float(n_at_bounds / max(arr.shape[0], 1)),
            "level": level,
            "draws": arr,
        }

    @staticmethod
    def format_bootstrap(boot: dict[str, Any]) -> str:
        """Readable summary of :meth:`bootstrap_intervals`."""
        if not boot.get("intervals"):
            return (f"Bootstrap failed: {boot.get('note', 'no draws')} "
                    f"({boot.get('n_failed', 0)} resamples failed).")
        lines = [
            f"Bootstrap {boot['level']:.0%} intervals "
            f"({boot['n_draws']} of {boot['n_requested']} resamples converged)",
            "=" * 60,
        ]
        for name, (lo_, hi_) in boot["intervals"].items():
            lines.append(f"  {name:<20} median {boot['median'][name]:>9.4f}   "
                         f"[{lo_:>9.4f}, {hi_:>9.4f}]")
        if boot["n_failed"]:
            lines.append(f"  {boot['n_failed']} resample(s) did not converge.")
        if boot["frac_at_bounds"] > 0.05:
            lines += [
                "",
                f"  WARNING: {boot['frac_at_bounds']:.0%} of resamples ended on",
                "  a parameter bound, so the parameter is not identified in",
                "  those fits. The interval understates the true uncertainty",
                "  however narrow it looks.",
            ]
        return "\n".join(lines)

    # -- analysis ---------------------------------------------------------

    def ph_response(
        self,
        peptide: str,
        acid: str,
        ph_grid: Sequence[float],
        pep_conc_M: float,
        acid_total_M: float,
        **condition_kw,
    ):
        """Predicted FICI across pH for one peptide-acid pair.

        This is the model's headline output: a curve that says at which pH a
        given combination is most synergistic. It is a genuine prediction,
        since the pH dependence comes from the speciation and charge models
        rather than from anything fitted at those pH values.
        """
        import pandas as pd

        from ..features import Condition, featurise

        conds = [
            Condition(peptide=peptide, acid=acid, pH=float(ph),
                      acid_total_M=acid_total_M, **condition_kw)
            for ph in ph_grid
        ]
        feats = featurise(conds, warn_unverified=False)
        anion_frac = (feats["acid_free_anion_M"].to_numpy()
                      / np.clip(feats["acid_total_M"].to_numpy(), 1e-30, None))
        undissoc_frac = feats["acid_undissoc_frac"].to_numpy()
        charge = feats["pep_charge"].to_numpy()

        gamma = self.interaction_gamma(undissoc_frac, anion_frac, charge)
        fici = self.fici_from_gamma(gamma)
        margin = self.inhibition_margin(
            np.full(len(feats), pep_conc_M), feats["acid_total_M"].to_numpy(),
            undissoc_frac, anion_frac, charge,
        )
        return pd.DataFrame({
            "pH": list(ph_grid),
            "fici": fici,
            "interpretation": classify_fici(fici),
            "gamma": gamma,
            "inhibits": margin >= 1.0,
            "pep_charge": charge,
            "acid_undissoc_frac": undissoc_frac,
            "acid_undissoc_M": feats["acid_undissoc_M"].to_numpy(),
            "acid_free_anion_frac": anion_frac,
        })

    def optimal_pH(
        self, peptide: str, acid: str, pep_conc_M: float,
        acid_total_M: float, ph_grid: Sequence[float] | None = None,
        **condition_kw,
    ) -> tuple[float, float]:
        """pH at which the predicted FICI is lowest, and that FICI.

        The practical output for a formulator: given this peptide and this
        acid, where should the product sit?
        """
        grid = ph_grid if ph_grid is not None else np.linspace(3.0, 8.0, 101)
        resp = self.ph_response(peptide, acid, grid, pep_conc_M,
                                acid_total_M, **condition_kw)
        i = int(np.argmin(resp["fici"].to_numpy()))
        return float(resp["pH"].iloc[i]), float(resp["fici"].iloc[i])
