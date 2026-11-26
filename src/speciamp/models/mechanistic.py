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
Peptide potency scales with net charge. Writing Z(pH) for the peptide's net
charge at the pH the organism experiences:

    log10 MIC_P(pH) = log10 MIC_P_ref - alpha * (Z(pH) - Z_ref)

``alpha`` (decades of MIC per unit charge) is positive if cationicity helps,
which is the expectation for membrane-active peptides.

Weak-acid inhibition is driven by the undissociated, membrane-permeant form, so
the acid's potency is approximately pH-independent *when expressed in terms of
[HA]* -- that is the central result of weak-acid theory and the reason
speciation matters at all:

    MIC_acid,total(pH) = MIC_HA / alpha_HA(pH)

Under Loewe additivity the fractional inhibitory concentration index is

    FICI_additive = [P]/MIC_P(pH) + [HA]/MIC_HA

Real combinations deviate from additivity. We model the deviation in log space
with two competing mechanisms, each with one parameter:

    ln FICI = ln FICI_additive - gamma_syn * S + gamma_ant * A

    S = co-action drive      = (normalised [HA]) * (normalised Z)      [H2]
    A = ion-pairing drive    = (normalised [A-]_free) * (normalised Z) [H1]

``gamma_syn > 0`` produces synergy (FICI below additive) where permeant acid and
cationic peptide coincide -- the co-titration hypothesis. ``gamma_ant > 0``
produces antagonism where free carboxylate anion is abundant enough to ion-pair
with the peptide and blunt its charge. The two drivers peak at different pH
values, which is what gives the model a non-monotonic pH response without any
free-form flexibility.

Interpreting the fitted parameters is the point. If ``gamma_syn`` fits to zero,
the co-titration hypothesis is not supported by the data, and that is a result
worth reporting.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

logger = logging.getLogger(__name__)

# FICI interpretation thresholds, following the convention used throughout the
# bacteriocin literature (e.g. FICI <= 0.5 synergy).
FICI_SYNERGY = 0.5
FICI_ANTAGONISM = 4.0


def classify_fici(fici: float | np.ndarray) -> np.ndarray:
    """Label FICI values as synergy / indifference / antagonism."""
    f = np.asarray(fici, dtype=float)
    out = np.full(f.shape, "indifference", dtype=object)
    out[f <= FICI_SYNERGY] = "synergy"
    out[f > FICI_ANTAGONISM] = "antagonism"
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
            lines += ["", "Standard errors:"]
            lines += [f"  {k:<20} {v:.4f}" for k, v in se.items()]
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

    #: Parameters fitted by default. ``z_ref`` is held fixed because it only
    #: re-centres the charge scale and trades off exactly against
    #: ``log10_mic_p_ref``.
    DEFAULT_FREE = ("log10_mic_p_ref", "alpha", "log10_mic_ha",
                    "gamma_syn", "gamma_ant")

    def __init__(
        self,
        params: MechanisticParams | None = None,
        free: Sequence[str] | None = None,
        charge_scale: float = 10.0,
        acid_scale: float = 0.05,
    ) -> None:
        self.params = params or MechanisticParams()
        self.free = tuple(free or self.DEFAULT_FREE)
        # Normalisation constants for the interaction drivers. Fixed rather
        # than fitted so that gamma_syn and gamma_ant stay comparable across
        # datasets and interpretable in magnitude.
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

    def _drivers(self, undissoc_M, free_anion_M, pep_charge):
        z = np.clip(np.asarray(pep_charge, dtype=float), 0.0, None) / self.charge_scale
        s = np.asarray(undissoc_M, dtype=float) / self.acid_scale * z
        a = np.asarray(free_anion_M, dtype=float) / self.acid_scale * z
        return s, a

    def predict_log_fici(
        self,
        pep_conc: np.ndarray,
        undissoc_M: np.ndarray,
        free_anion_M: np.ndarray,
        undissoc_frac: np.ndarray,
        pep_charge: np.ndarray,
        acid_total_M: np.ndarray,
        p: MechanisticParams | None = None,
    ) -> np.ndarray:
        """Natural log of the predicted FICI."""
        p = p or self.params
        mic_p = self.mic_peptide(pep_charge, p)
        mic_a = self.mic_acid_total(undissoc_frac, p)

        fic_p = np.asarray(pep_conc, dtype=float) / np.clip(mic_p, 1e-30, None)
        fic_a = np.asarray(acid_total_M, dtype=float) / np.clip(mic_a, 1e-30, None)
        additive = np.clip(fic_p + fic_a, 1e-12, None)

        s, a = self._drivers(undissoc_M, free_anion_M, pep_charge)
        return np.log(additive) - p.gamma_syn * s + p.gamma_ant * a

    def predict_fici(self, *args, **kwargs) -> np.ndarray:
        return np.exp(self.predict_log_fici(*args, **kwargs))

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
        required = ["acid_undissoc_M", "acid_free_anion_M", "acid_undissoc_frac",
                    "pep_charge", "acid_total_M", pep_conc_col]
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
            "gamma_syn": (0.0, 20.0),
            "gamma_ant": (0.0, 20.0),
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
                cols[pep_conc_col], cols["acid_undissoc_M"],
                cols["acid_free_anion_M"], cols["acid_undissoc_frac"],
                cols["pep_charge"], cols["acid_total_M"], p,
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
        fici = self.predict_fici(
            np.full(len(feats), pep_conc_M),
            feats["acid_undissoc_M"].to_numpy(),
            feats["acid_free_anion_M"].to_numpy(),
            feats["acid_undissoc_frac"].to_numpy(),
            feats["pep_charge"].to_numpy(),
            feats["acid_total_M"].to_numpy(),
        )
        return pd.DataFrame({
            "pH": list(ph_grid),
            "fici": fici,
            "interpretation": classify_fici(fici),
            "pep_charge": feats["pep_charge"].to_numpy(),
            "acid_undissoc_M": feats["acid_undissoc_M"].to_numpy(),
            "acid_free_anion_M": feats["acid_free_anion_M"].to_numpy(),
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
