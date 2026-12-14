"""Verified bibliography of the lattice-perturbation-theory module (``theory.lattice_pt``).

This registry is the single source for the references that the module's ``report()`` method prints and for the
bibliography of the accompanying PDF. Nothing else in the package should keep its own reference list: add or correct
an entry here and both outputs follow.

Rules (AGENTS.md, "Attribution"):

- Every published entry was checked on 2026-11-01 against publisher metadata: DOIs through
  ``https://api.crossref.org/works/<DOI>``, arXiv ids through ``http://export.arxiv.org/api/query?id_list=<id>``.
  Titles, authors and years are copied from that metadata (Crossref where a DOI exists). ``verified`` records which
  service was used. Web resources without a DOI or arXiv id were checked by opening their URL; they say so.
- ``specifics`` lists equation, table or section numbers ONLY where the repository record
  (the agents' verified literature notes, or a toolkit docstring) states that they were read in the primary source. An empty string means no number has been read; none may be added
  from memory.
- Constants quoted in ``used_for`` keep their published rounding.
- Unpublished contributions (derivations, code, audits, requirements) are entries too, credited by name, with
  ``verified="unpublished (repository record)"``.

The module is stdlib-only so that it can be imported standalone (for example by a PDF build script).
"""


from dataclasses import dataclass

__all__ = ["Reference", "REFERENCES", "references", "bibtex", "format_reference"]

_CR = "Crossref 2026-11-01"
_AX = "arXiv API 2026-11-01"
_CRAX = "Crossref + arXiv API 2026-11-01"
_UNPUB = "unpublished (repository record)"
_NOTES = "betafn._analysis_engine.theory.lattice_pt.archive"


@dataclass(frozen=True)
class Reference:
    """One bibliography entry. See the module docstring for the meaning of ``verified`` and ``specifics``."""

    key: str
    authors: str  # comma-separated full names, as returned by the publisher metadata
    title: str
    venue: str
    year: int
    doi: str | None
    arxiv: str | None
    url: str | None
    used_for: str
    verified: str
    specifics: str


REFERENCES: tuple[Reference, ...] = (
    # ------------------------------------------------------------------ gradient flow and the GF coupling
    Reference(
        key="Luscher2010",
        authors="Martin Lüscher",
        title="Properties and uses of the Wilson flow in lattice QCD",
        venue="JHEP 08 (2010) 071",
        year=2010,
        doi="10.1007/JHEP08(2010)071",
        arxiv="1006.4518",
        url=None,
        used_for=(
            "Defines the Wilson flow, the energy density E and its one-loop continuum expansion, which give the "
            "continuum limit of the one-loop coefficient X1 that the lattice artifact Delta(t/a^2) is measured "
            "against. Read as arXiv v3, which includes the erratum."
        ),
        verified=_CRAX,
        specifics=(
            "Eq. (2.1) E = 1/4 G^a G^a; Eq. (3.1) plaquette E; Eq. (2.33); Eq. (2.34) <E> = 3(N^2-1)/(32 pi t^2) "
            "alpha(q)[1 + k1 alpha]; Eq. (2.35) k1 = 1.097787 + 0.0075552 Nf for N = 3 (arXiv v3, per literature.md)"
        ),
    ),
    Reference(
        key="Luscher2014erratum",
        authors="Martin Lüscher",
        title="Erratum: Properties and uses of the Wilson flow in lattice QCD",
        venue="JHEP 03 (2014) 092",
        year=2014,
        doi="10.1007/JHEP03(2014)092",
        arxiv=None,
        url=None,
        used_for="Erratum to Luscher2010; the repository notes read arXiv v3 of 1006.4518, which incorporates it.",
        verified=_CR,
        specifics="",
    ),
    Reference(
        key="Fodor2012",
        authors="Zoltan Fodor, Kieran Holland, Julius Kuti, Daniel Nogradi, Chik Him Wong",
        title="The Yang-Mills gradient flow in finite volume",
        venue="JHEP 11 (2012) 007",
        year=2012,
        doi="10.1007/JHEP11(2012)007",
        arxiv="1208.1051",
        url=None,
        used_for="Gradient-flow coupling literature: the finite-volume gradient-flow coupling g^2 proportional to t^2 <E>.",
        verified=_CRAX,
        specifics="",
    ),
    Reference(
        key="Fodor2014",
        authors="Zoltan Fodor, Kieran Holland, Julius Kuti, Santanu Mondal, Daniel Nogradi, Chik Him Wong",
        title="The lattice gradient flow at tree-level and its improvement",
        venue="JHEP 09 (2014) 018",
        year=2014,
        doi="10.1007/JHEP09(2014)018",
        arxiv="1406.0827",
        url=None,
        used_for=(
            "Tree-level normalization of the coupling (implemented in stages/tree_level/tln.py); its infinite-volume "
            "limit is the tree-level denominator E0 of X1 = E1/E0. The paper computes tree level only; one loop at "
            "finite a is stated to be beyond its scope."
        ),
        verified=_CRAX,
        specifics=(
            "Eq. (6.2) (tln.py docstring); Table 1, recorded in literature.md as '(W flow, S action): plaquette "
            "C2 = 5/72, clover C2 = -7/72, Symanzik C2 = 1/8'"
        ),
    ),
    Reference(
        key="Harlander2016",
        authors="Robert V. Harlander, Tobias Neumann",
        title="The perturbative QCD gradient flow to three loops",
        venue="JHEP 06 (2016) 161",
        year=2016,
        doi="10.1007/JHEP06(2016)161",
        arxiv="1606.03756",
        url=None,
        used_for="Independent cross-reference for the one-loop continuum coefficient k1 of <E>.",
        verified=_CRAX,
        specifics="Eq. (38) (literature.md)",
    ),
    Reference(
        key="Hasenfratz2020",
        authors="Anna Hasenfratz, Oliver Witzel",
        title="Continuous renormalization group β function from lattice simulations",
        venue="Phys. Rev. D 101 (2020) 034514",
        year=2020,
        doi="10.1103/PhysRevD.101.034514",
        arxiv="1910.06408",
        url=None,
        used_for=(
            "Continuous beta function beta = -t dg^2/dt of the gradient-flow coupling, whose g^2 -> 0 lattice "
            "artifact at fixed t/a^2 is the quantity Delta(t/a^2) computed here."
        ),
        verified=_CRAX,
        specifics="",
    ),
    Reference(
        key="Hasenfratz2023",
        authors="Anna Hasenfratz, Curtis T. Peterson, Jake van Sickle, Oliver Witzel",
        title="Λ parameter of the SU(3) Yang-Mills theory from the continuous β function",
        venue="Phys. Rev. D 108 (2023) 014502",
        year=2023,
        doi="10.1103/PhysRevD.108.014502",
        arxiv="2303.00704",
        url=None,
        used_for="Continuous-beta-function analysis to which the toolkit's continuum fit, and hence Delta, belongs.",
        verified=_CRAX,
        specifics="",
    ),
    # ------------------------------------------------------------------ lattice actions
    Reference(
        key="LuscherWeisz1985",
        authors="M. Lüscher, P. Weisz",
        title="On-shell improved lattice gauge theories",
        venue="Commun. Math. Phys. 97 (1985) 59-77",
        year=1985,
        doi="10.1007/BF01206178",
        arxiv=None,
        url=None,
        used_for=(
            "The tree-level Lüscher-Weisz (Symanzik-improved) gauge action of the production ensembles, whose "
            "propagator and vertices enter every one-loop diagram."
        ),
        verified=_CR,
        specifics="",
    ),
    Reference(
        key="LuscherWeisz1985erratum",
        authors="M. Lüscher, P. Weisz",
        title="On-shell improved lattice gauge theories",
        venue="Commun. Math. Phys. 98 (1985) 433 (erratum)",
        year=1985,
        doi="10.1007/BF01205792",
        arxiv=None,
        url=None,
        used_for="Erratum to LuscherWeisz1985, cited with it.",
        verified=_CR,
        specifics="",
    ),
    Reference(
        key="Follana2007",
        authors="E. Follana, Q. Mason, C. Davies, K. Hornbostel, G. P. Lepage, J. Shigemitsu, H. Trottier, K. Wong",
        title="Highly improved staggered quarks on the lattice with applications to charm physics",
        venue="Phys. Rev. D 75 (2007) 054502",
        year=2007,
        doi="10.1103/PhysRevD.75.054502",
        arxiv="hep-lat/0610092",
        url=None,
        used_for=(
            "Defines the HISQ sea-quark action (general action context, full HTML read by agent B). The exact "
            "production coefficients and phase conventions were taken from the inspected QEX implementation, "
            "not from a presumed paper default."
        ),
        verified=_CRAX,
        specifics="",
    ),
    Reference(
        key="Osborn_QEX",
        authors="James Osborn",
        title="QEX: Quantum EXpressions lattice field theory framework",
        venue="software, https://github.com/jcosborn/qex (MIT license)",
        year=2026,
        doi=None,
        arxiv=None,
        url="https://github.com/jcosborn/qex",
        used_for=(
            "The production HMC code (milc-qcd/qex/src/alphas/{alphas.nim, alphashisq.nim}); agents A and B read the "
            "exact gauge action, HISQ coefficients and flow from it to match the perturbative discretization. "
            "Year is the access year; source hashes are recorded in B-fermion-lpt/package_result.py."
        ),
        verified="URL + GitHub API 2026-11-01 (owner name and description)",
        specifics="",
    ),
    # ------------------------------------------------------------------ bare-to-MSbar matching and HISQ corrections
    Reference(
        key="Skouroupathis2007",
        authors="A. Skouroupathis, H. Panagopoulos",
        title="Λ-parameter of lattice QCD with Symanzik improved gluon actions",
        venue="Phys. Rev. D 76 (2007) 114514",
        year=2007,
        doi="10.1103/PhysRevD.76.114514",
        arxiv="0709.3239",
        url=None,
        used_for=(
            "Bare-to-MSbar one-loop matching l0 for tree-level Symanzik glue (c0 = 5/3, c1 = -1/12): "
            "a1 = 0.04217165191(7), a2 = -0.0833756545(3), SU(3) l0^g = -0.2360697, Lambda_L/Lambda_MS(Nf=0) = "
            "0.18369; gives the pure-gauge continuum constant of X1."
        ),
        verified=_CRAX,
        specifics=(
            "Eq. (15) bare-to-MSbar conversion; Eq. (16); Eq. (21) fermions add independently; Eq. (22) and Table II "
            "set 2 for l0^g (agent B's re-reading of v1; an earlier note had 'Eq. 25'); Table III reproduced"
        ),
    ),
    Reference(
        key="Adams2008",
        authors="David H. Adams",
        title="Relation between bare lattice coupling and MSbar coupling at one loop with general lattice fermions",
        venue="Phys. Rev. D 78 (2008) 014512",
        year=2008,
        doi="10.1103/PhysRevD.78.014512",
        arxiv="hep-lat/0602023",
        url=None,
        used_for=(
            "Unimproved staggered fermion contribution l0^f = 0.0026247621012431485 per taste (one unrooted field = "
            "4 tastes); used for the bare-lattice fermion oracle of the continuum limit of X1_f."
        ),
        verified=_CRAX,
        specifics="Eq. (59) l0^f; Eq. (14) bare-MSbar relation (arXiv v3 full HTML, agent B)",
    ),
    Reference(
        key="Hart2009",
        authors="A. Hart, G. M von Hippel, R. R. Horgan",
        title=(
            "Radiative corrections to the lattice gluon action for highly improved staggered quarks and the effect "
            "of such corrections on the static potential"
        ),
        venue="Phys. Rev. D 79 (2009) 074008",
        year=2009,
        doi="10.1103/PhysRevD.79.074008",
        arxiv="0812.0503",
        url=None,
        used_for=(
            "HISQ fermion one-loop counterterms to the Lüscher-Weisz coefficients, c1f = .0110(3), c2f = .0016(3), "
            "c0f = -.1008(34) per flavour; checked and found NOT to be a bare-to-MSbar coupling matching constant."
        ),
        verified=_CRAX,
        specifics="Eq. (8); Eq. (14); Eq. (33) (full PDF, agent B 2026-10-30)",
    ),
    Reference(
        key="Hart2008proc",
        authors="A. Hart, G. M. von Hippel, R. R. Horgan",
        title="Perturbative calculations for the HISQ action: the gluon action at O(N_f α_s a^2)",
        venue="PoS LATTICE2008 (2008) 046",
        year=2008,
        doi=None,
        arxiv="0808.1791",
        url=None,
        used_for="Proceedings companion of Hart2009, read to confirm the same distinction (journal ref from arXiv).",
        verified=_AX,
        specifics="Eqs. (7.1), (7.2) c1/c2 results; Eq. (3.3) matching (full PDF, agent B 2026-10-30)",
    ),
    Reference(
        key="Lee2002",
        authors="Weonjong Lee",
        title="Perturbative improvement of staggered fermions using fat links",
        venue="Phys. Rev. D 66 (2002) 114504",
        year=2002,
        doi="10.1103/PhysRevD.66.114504",
        arxiv="hep-lat/0208032",
        url=None,
        used_for=(
            "Perturbative expansion of SU(3)-projected fat links: B(1) unchanged, B(2) = -(i/2) Lambda(2)[A,A]. "
            "Uses Hermitian link fields; the toolkit derivation uses anti-Hermitian ones, so a convention "
            "conversion is required before comparing signs."
        ),
        verified=_CRAX,
        specifics="Eq. (10); Eq. (13); Eq. (16) (arXiv v4 PDF, agent B 2026-10-30)",
    ),
    Reference(
        key="LeeSharpe2002",
        authors="Weonjong Lee, Stephen R. Sharpe",
        title="One-loop matching coefficients for improved staggered bilinears",
        venue="Phys. Rev. D 66 (2002) 114501",
        year=2002,
        doi="10.1103/PhysRevD.66.114501",
        arxiv="hep-lat/0208018",
        url=None,
        used_for="Form factors of smeared (HYP) staggered links in lattice perturbation theory (background).",
        verified=_CRAX,
        specifics="",
    ),
    Reference(
        key="DeGrand2003",
        authors="Thomas DeGrand",
        title="One loop matching coefficients for a variant overlap action and some of its simpler relatives",
        venue="Phys. Rev. D 67 (2003) 014507",
        year=2003,
        doi="10.1103/PhysRevD.67.014507",
        arxiv="hep-lat/0210028",
        url=None,
        used_for="Form factor of HYP-smeared links in lattice perturbation theory (background).",
        verified=_CRAX,
        specifics="",
    ),
    Reference(
        key="Burgio1996",
        authors="Giuseppe Burgio, Sergio Caracciolo, Andrea Pelissetto",
        title="Algebraic algorithm for the computation of one-loop Feynman diagrams in lattice QCD with Wilson fermions",
        venue="Nucl. Phys. B 478 (1996) 687-719",
        year=1996,
        doi="10.1016/0550-3213(96)00428-2",
        arxiv="hep-lat/9607010",
        url=None,
        used_for=(
            "Published Wilson squared-propagator finite part F0 = 4.369225233874758, used only to validate agent B's "
            "Schwinger-parameter integration (agreement within 1.7e-15); no Wilson-fermion result replaces HISQ."
        ),
        verified=_CRAX,
        specifics="Eq. (3.23) definition of F0; Table 1 (agent B, primary PDF)",
    ),
    # ------------------------------------------------------------------ lattice perturbation theory tools
    Reference(
        key="Hart2009HiPPy",
        authors="A. Hart, G.M. von Hippel, R.R. Horgan, E.H. Müller",
        title="Automated generation of lattice QCD Feynman rules",
        venue="Comput. Phys. Commun. 180 (2009) 2698-2716",
        year=2009,
        doi="10.1016/j.cpc.2009.04.021",
        arxiv="0904.0375",
        url=None,
        used_for=(
            "HiPPy/HPsrc: the gauge-action vertex files used by agents A and B (CPC Program Library archive AEDX_v1_0, "
            "GNU GPL v2; see archive/research_2026-10-29/B-fermion-lpt/gauge_flow/THIRD_PARTY.md)."
        ),
        verified=_CRAX,
        specifics="",
    ),
    Reference(
        key="Monahan2013",
        authors="Christopher Monahan",
        title="Automated lattice perturbation theory",
        venue="PoS LATTICE2013 (2013) 021",
        year=2013,
        doi=None,
        arxiv="1310.4536",
        url=None,
        used_for="Survey of automated lattice perturbation theory tools, read by agent B when choosing tooling (background).",
        verified=_AX,
        specifics="",
    ),
    Reference(
        key="Ammer2024",
        authors="Maximilian Ammer, Stephan Dürr",
        title="Stout smearing and Wilson flow in lattice perturbation theory",
        venue="Phys. Rev. D 110 (2024) 054504",
        year=2024,
        doi="10.1103/PhysRevD.110.054504",
        arxiv="2406.03493",
        url=None,
        used_for="Perturbative expansion of stout smearing and the Wilson flow through O(g0^3); explicit lattice-flow kernels (background, full HTML read).",
        verified=_CRAX,
        specifics="",
    ),
    # ------------------------------------------------------------------ NSPT and existing one-loop flow results
    Reference(
        key="Luscher2015ISPT",
        authors="Martin Lüscher",
        title="Instantaneous stochastic perturbation theory",
        venue="JHEP 04 (2015) 142",
        year=2015,
        doi="10.1007/JHEP04(2015)142",
        arxiv="1412.5311",
        url=None,
        used_for="Instantaneous stochastic perturbation theory; background for stochastic (NSPT) extensions to higher loops.",
        verified=_CRAX,
        specifics="",
    ),
    Reference(
        key="DallaBrida2016",
        authors="Mattia Dalla Brida, Martin Lüscher",
        title="The gradient flow coupling from numerical stochastic perturbation theory",
        venue="arXiv preprint",
        year=2016,
        doi=None,
        arxiv="1612.04955",
        url=None,
        used_for="NSPT computation of the gradient-flow coupling (background; arXiv metadata gives no journal reference).",
        verified=_AX,
        specifics="",
    ),
    Reference(
        key="DallaBrida2017",
        authors="Mattia Dalla Brida, Martin Lüscher",
        title="SMD-based numerical stochastic perturbation theory",
        venue="Eur. Phys. J. C 77 (2017) 308",
        year=2017,
        doi="10.1140/epjc/s10052-017-4839-0",
        arxiv="1703.04396",
        url=None,
        used_for=(
            "SMD-based NSPT (the update used in agent A's NSPT runs, DERIVATION_A.md) and a published one-loop flow-coupling artifact in "
            "Schrödinger-functional finite volume with Wilson action and flow, k1 = a0 + (a1 + b1 ln L) L^-2, i.e. "
            "a logarithm is present."
        ),
        verified=_CRAX,
        specifics="",
    ),
    Reference(
        key="Ishikawa2024",
        authors="Ken-Ichi Ishikawa, Masanori Okawa, Hironori Takei",
        title="Perturbative gradient flow coupling of the twisted Eguchi-Kawai model with the numerical stochastic perturbation theory",
        venue="arXiv preprint",
        year=2024,
        doi=None,
        arxiv="2410.15668",
        url=None,
        used_for=(
            "Large-N NSPT result for the one-loop flow coupling (Wilson action and flow): fit with clover "
            "A0 = 0.00577(139) ('t Hooft units) for t in [0.9, 6.3] and 0.00030(634) for [2.1, 6.3]; used as a "
            "large-N cross-check: the agent-derived continuum limit of X1 was checked against it to 9 digits "
            "(literature.md)."
        ),
        verified=_AX,
        specifics="",
    ),
    Reference(
        key="Takei2025",
        authors="Hironori Takei, Ken-Ichi Ishikawa, Masanori Okawa",
        title=(
            "The perturbative computation of the gradient flow coupling for the twisted Eguchi-Kawai model with the "
            "numerical stochastic perturbation theory"
        ),
        venue="arXiv preprint",
        year=2025,
        doi=None,
        arxiv="2501.18175",
        url=None,
        used_for="Companion of Ishikawa2024 (background).",
        verified=_AX,
        specifics="",
    ),
    Reference(
        key="Takeda2004",
        authors="Shinji Takeda, Sinya Aoki, Kiyotomo Ide",
        title=(
            "A perturbative determination of O(a) boundary improvement coefficients for the Schrödinger functional "
            "coupling at 1-loop with improved gauge actions"
        ),
        venue="Nucl. Phys. B Proc. Suppl. 129-130 (2004) 408-410",
        year=2004,
        doi="10.1016/S0920-5632(03)02597-0",
        arxiv="hep-lat/0309160",
        url=None,
        used_for="Example that one-loop step-scaling lattice artifacts delta_1(a/L) of Schrödinger-functional couplings are nonzero (background).",
        verified=_CRAX,
        specifics="",
    ),
    Reference(
        key="PerezRubio2011",
        authors="Paula Pérez-Rubio, Stefan Sint, Shinji Takeda",
        title="An O(a) modified lattice set-up of the Schrödinger functional in SU(3) gauge theory",
        venue="arXiv preprint",
        year=2011,
        doi=None,
        arxiv="1105.0110",
        url=None,
        used_for="Second example of nonzero one-loop Schrödinger-functional step-scaling artifacts (background; arXiv metadata gives no journal reference).",
        verified=_AX,
        specifics="",
    ),
    # ------------------------------------------------------------------ numerical methods used in production
    Reference(
        key="DLMF",
        authors="National Institute of Standards and Technology (DLMF Project)",
        title="NIST Digital Library of Mathematical Functions",
        venue="Release 1.2.8 of 2026-09-15, https://dlmf.nist.gov/",
        year=2026,
        doi=None,
        arxiv=None,
        url="https://dlmf.nist.gov/",
        used_for=(
            "Special-function identities behind the exact reference terms: the Euler-Kummer integral (Kummer 1F1 "
            "transforms), Jacobi-Anger expansion, Rodrigues formula, modified-Bessel recurrences and Miller backward "
            "recursion, Simpson/Gauss error formulas, and Watson's lemma for the large-t expansion."
        ),
        verified="URL opened 2026-11-01 (release 1.2.8)",
        specifics=(
            "13.4.1; 10.35.2; 10.39.5; 18.5.5 and Table 18.5.1; 3.5.6; 3.5.19-3.5.20; §3.5(v); 10.29.1; 10.32.9; "
            "§3.6(iii); §10.74(iv) (opened by agent B 2026-10-30, toolkit docstrings); §2.3(ii), Eqs. 2.3.7-2.3.9 "
            "(Watson's lemma, including logarithmic factors; opened by agent B 2026-11-01)"
        ),
    ),
    Reference(
        key="Filon1930",
        authors="L. N. G. Filon",
        title="III.—On a Quadrature Formula for Trigonometric Integrals",
        venue="Proc. R. Soc. Edinburgh 49 (1930) 38-47",
        year=1930,
        doi="10.1017/S0370164600026262",
        arxiv=None,
        url=None,
        used_for=(
            "Product (Filon-type) integration: the smooth radial density of the gauge self-energy insertion is "
            "approximated by cubics and integrated exactly against the heat weight (_a_insertion.py)."
        ),
        verified=_CR,
        specifics="",
    ),
    Reference(
        key="Duffy1982",
        authors="Michael G. Duffy",
        title="Quadrature Over a Pyramid or Cube of Integrands with a Singularity at a Vertex",
        venue="SIAM J. Numer. Anal. 19 (1982) 1260-1262",
        year=1982,
        doi="10.1137/0719090",
        arxiv=None,
        url=None,
        used_for="Pyramid (Duffy) maps around integrable point singularities of the momentum integrands. A Duffy-pyramid reference was also tried for the cells containing k = 0 and not adopted; there the joint inner-quadrature error is measured against an order-20 tensor Gauss-Legendre reference (checked against order 28).",
        verified=_CR,
        specifics="",
    ),
    Reference(
        key="GenzMalik1980",
        authors="A.C. Genz, A.A. Malik",
        title="Remarks on algorithm 006: An adaptive algorithm for numerical integration over an N-dimensional rectangular region",
        venue="J. Comput. Appl. Math. 6 (1980) 295-302",
        year=1980,
        doi="10.1016/0771-050X(80)90039-X",
        arxiv=None,
        url=None,
        used_for="Adaptive cubature rule (via SciPy's implementation) in agent B's adaptive-cubature feasibility plan; not part of the production evaluator.",
        verified=_CR,
        specifics="",
    ),
    Reference(
        key="LawsonHanson1995",
        authors="Charles L. Lawson, Richard J. Hanson",
        title="Solving Least Squares Problems",
        venue="SIAM (1995)",
        year=1995,
        doi="10.1137/1.9781611971217",
        arxiv=None,
        url=None,
        used_for="Non-negative least squares (scipy.optimize.nnls) for agent A's direction design (design_s3.py) of the radial self-energy density.",
        verified=_CR,
        specifics="",
    ),
    Reference(
        key="Higham2002",
        authors="Nicholas J. Higham",
        title="Accuracy and Stability of Numerical Algorithms",
        venue="SIAM, 2nd ed. (2002)",
        year=2002,
        doi="10.1137/1.9780898718027",
        arxiv=None,
        url=None,
        used_for="Standard Horner rounding bound, computed per call for the long-double heat-bank evaluation.",
        verified=_CR,
        specifics="",
    ),
    Reference(
        key="HorvitzThompson1952",
        authors="D. G. Horvitz, D. J. Thompson",
        title="A Generalization of Sampling Without Replacement from a Finite Universe",
        venue="J. Am. Stat. Assoc. 47 (1952) 663-685",
        year=1952,
        doi="10.1080/01621459.1952.10483446",
        arxiv=None,
        url=None,
        used_for="Sampled estimator of the O2 joint-inner-quadrature error (Poisson design; unbiased variance estimator).",
        verified=_CR,
        specifics="",
    ),
    Reference(
        key="LiuZhao2018",
        authors="Rui-Li Liu, Feng-Zhen Zhao",
        title="New Sufficient Conditions for Log-Balancedness, With Applications to Combinatorial Sequences",
        venue="J. Integer Sequences 21 (2018) Article 18.5.7",
        year=2018,
        doi=None,
        arxiv=None,
        url="https://cs.uwaterloo.ca/journals/JIS/VOL21/Liu/liu19.pdf",
        used_for="Domb recurrence and walk-count interpretation, from which agent B derived the 4D Wilson moment ODE and Chebyshev recurrence (WILSON_MOMENT_RECURRENCE.md).",
        verified="URL opened 2026-11-01 (title and authors from the PDF)",
        specifics="Section 3.10, Eq. (26) (agent B 2026-10-30)",
    ),
    # ------------------------------------------------------------------ routes examined and not adopted
    Reference(
        key="Bostan2013",
        authors="Alin Bostan, Pierre Lairez, Bruno Salvy",
        title="Creative telescoping for rational functions using the Griffiths-Dwork method",
        venue="Proc. ISSAC 2013 (ACM) 93-100",
        year=2013,
        doi="10.1145/2465506.2465935",
        arxiv="1301.4313",
        url=None,
        used_for="Background for a differential-equation (creative telescoping) route examined and not adopted; massless lattice poles need extra treatment.",
        verified=_CRAX + " (title from arXiv; Crossref's title field is truncated)",
        specifics="Introduction, Eq. (1) and following paragraph (arXiv v2, agent B)",
    ),
    Reference(
        key="Lairez2016",
        authors="Pierre Lairez",
        title="Computing periods of rational integrals",
        venue="Math. Comp. 85 (2016) 1719-1752",
        year=2016,
        doi="10.1090/mcom/3054",
        arxiv="1404.5069",
        url=None,
        used_for="Background for the same not-adopted Picard-Fuchs route; feasibility for the 8D lattice kernels not established.",
        verified=_CRAX + " (Crossref issued 2015-11-06 online; volume 85 is 2016)",
        specifics="",
    ),
    Reference(
        key="Koutschan2013",
        authors="Christoph Koutschan",
        title="Creative Telescoping for Holonomic Functions",
        venue="in Computer Algebra in Quantum Field Theory, Texts & Monographs in Symbolic Computation, Springer (2013) 171-194",
        year=2013,
        doi="10.1007/978-3-7091-1616-6_7",
        arxiv="1307.4554",
        url=None,
        used_for="Background for the not-adopted ODE route (closure theorems; applying it to the full singular lattice integrand is a research proposal).",
        verified=_CRAX,
        specifics="Theorems 1 and 2; Eqs. (5)-(7) (institution-hosted full text, agent B)",
    ),
    Reference(
        key="Lairez2023",
        authors="Pierre Lairez, Pierre Vanhove",
        title="Algorithms for minimal Picard–Fuchs operators of Feynman integrals",
        venue="Lett. Math. Phys. 113 (2023) 37",
        year=2023,
        doi="10.1007/s11005-023-01661-3",
        arxiv="2209.10962",
        url=None,
        used_for="Background for the not-adopted rational-period route; applicability to the present singular cycles not asserted.",
        verified=_CRAX,
        specifics="",
    ),
    Reference(
        key="Tonien2026",
        authors="Joseph Tonien",
        title="Franel Numbers and a Continued Fraction Conjecture Discovered by the Ramanujan Machine",
        venue="Math. Intelligencer 48 (2026) 222-227",
        year=2026,
        doi="10.1007/s00283-025-10497-9",
        arxiv=None,
        url=None,
        used_for="Franel recurrence used in agent B's scalar Wilson-sunset heat-ODE prototype (not a full LPT result); attribution to Franel's 1894 original is via this paper.",
        verified=_CR,
        specifics="Eq. (3) (publisher full text, agent B)",
    ),
    Reference(
        key="Guttmann2010",
        authors="Anthony J Guttmann",
        title="Lattice Green's functions in all dimensions",
        venue="J. Phys. A 43 (2010) 305205",
        year=2010,
        doi="10.1088/1751-8113/43/30/305205",
        arxiv="1004.1435",
        url=None,
        used_for="Background on lattice Green functions; no equation from it is used.",
        verified=_CRAX,
        specifics="",
    ),
    Reference(
        key="FaddeevPopov1967",
        authors="L. D. Faddeev, V. N. Popov",
        title="Feynman diagrams for the Yang-Mills field",
        venue="Phys. Lett. B 25 (1967) 29-30",
        year=1967,
        doi="10.1016/0370-2693(67)90067-6",
        arxiv=None,
        url=None,
        used_for="Gauge fixing with ghost fields (the Faddeev-Popov procedure) in the perturbative expansion.",
        verified=_CR,
        specifics="",
    ),
    Reference(
        key="Trefethen2008",
        authors="Lloyd N. Trefethen",
        title="Is Gauss Quadrature Better than Clenshaw-Curtis?",
        venue="SIAM Rev. 50 (2008) 67-87",
        year=2008,
        doi="10.1137/060659831",
        arxiv=None,
        url=None,
        used_for="Convergence rate of Gauss-Legendre quadrature for functions analytic in a Bernstein ellipse.",
        verified=_CR,
        specifics="Theorem 4.5, Eq. (4.14) (read in the paper by agent A, 2026-11-01)",
    ),
    # ------------------------------------------------------------------ unpublished contributions
    Reference(
        key="AgentA2026",
        authors="Agent A (Claude Code session)",
        title="Gauge self-energy insertion, NSPT route and exact all-t insertion: derivations and code",
        venue=f"unpublished, {_NOTES}/A-gauge-nspt",
        year=2026,
        doi=None,
        arxiv=None,
        url=None,
        used_for=(
            "Derivation and code of the gauge self-energy insertion E1_A(t) (_a_insertion.py), the exact-density test, "
            "graded outer rule and partition, quadrature and large-t checks, the all-t error bounds, the sampled "
            "estimator of the joint inner-rule error, the fast table (_fast_table.py), and the verification of the "
            "production discretization from the HMC code."
        ),
        verified=_UNPUB,
        specifics="",
    ),
    Reference(
        key="AgentB2026",
        authors="Agent B (Codex session)",
        title="Flow/observable sector, HISQ insertion, tree normalization, heat compression and compact references: derivations and code",
        venue=f"unpublished, {_NOTES}/B-fermion-lpt",
        year=2026,
        doi=None,
        arxiv=None,
        url=None,
        used_for=(
            "Derivation and code of the flow and observable sector, HISQ fermion insertion, exact tree split, "
            "geometric heat compression with all-t bounds, compact IR references, gauge analytic matching, deep-tail "
            "bounds and the independent finite-volume calculation (modules _b_*; B-fermion-lpt/all_t)."
        ),
        verified=_UNPUB,
        specifics="",
    ),
    Reference(
        key="AgentC2026",
        authors="Agent C (Claude, auditor)",
        title="Audit of the error budget of the all-t one-loop calculation",
        venue="unpublished",
        year=2026,
        doi=None,
        arxiv=None,
        url=None,
        used_for="Independent audit of the error ledger, the sampled estimator and the fast path (2026-10-31/11-01).",
        verified=_UNPUB,
        specifics="",
    ),
    Reference(
        key="Peterson2026",
        authors="Curtis Peterson",
        title="Requirements, definitions and supervision of the one-loop lattice artifact calculation",
        venue="unpublished",
        year=2026,
        doi=None,
        arxiv=None,
        url=None,
        used_for=(
            "Problem statement, definitions and the accuracy target (1e-6 absolute for every flow time), "
            "2026-10-29 to 11-01."
        ),
        verified=_UNPUB,
        specifics="",
    ),
)

# BibTeX entry types; anything not listed is @article (published) or @misc (preprint, software, web, unpublished).
_BIBTYPE = {
    "Higham2002": "book",
    "LawsonHanson1995": "book",
    "Koutschan2013": "incollection",
    "Bostan2013": "inproceedings",
    "Hart2008proc": "inproceedings",
    "Monahan2013": "inproceedings",
}


def references() -> tuple[Reference, ...]:
    """All entries, in registry order."""
    return REFERENCES


def _is_unpublished(r: Reference) -> bool:
    return r.verified.startswith("unpublished")


def _bibtype(r: Reference) -> str:
    if r.key in _BIBTYPE:
        return _BIBTYPE[r.key]
    if r.doi is None or _is_unpublished(r):
        return "misc"
    return "article"


def _tex(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_")):
        s = s.replace(a, b)
    return s


def _bib_authors(r: Reference) -> str:
    # Collective or descriptive authors are braced as a single name; people are joined with "and".
    if _is_unpublished(r) and r.key != "Peterson2026" or r.key == "DLMF":
        return "{" + _tex(r.authors) + "}"
    return " and ".join(_tex(a.strip()) for a in r.authors.split(","))


def bibtex() -> str:
    """Render every entry as BibTeX (UTF-8; for biblatex/biber or a UTF-8-aware bibtex)."""
    out = []
    for r in REFERENCES:
        typ = _bibtype(r)
        fields = [("author", _bib_authors(r)), ("title", "{" + _tex(r.title) + "}")]
        venue = _tex(r.venue)
        if typ == "article":
            fields.append(("journal", venue))
        elif typ == "book":
            fields.append(("publisher", venue))
        elif typ in ("incollection", "inproceedings"):
            fields.append(("booktitle", venue))
        else:
            fields.append(("howpublished", venue))
        fields.append(("year", str(r.year)))
        if r.doi:
            fields.append(("doi", r.doi))
        if r.arxiv:
            fields += [("eprint", r.arxiv), ("archivePrefix", "arXiv")]
        if r.url:
            fields.append(("url", r.url))
        note = r.used_for + (" [" + r.specifics + "]" if r.specifics else "") + " Verified: " + r.verified + "."
        fields.append(("note", "{" + _tex(note) + "}"))
        body = ",\n".join(f"  {k} = {{{v}}}" if not v.startswith("{") else f"  {k} = {v}" for k, v in fields)
        out.append(f"@{typ}{{{r.key},\n{body}\n}}")
    return "\n\n".join(out) + "\n"


def format_reference(r: Reference) -> str:
    """One-line human-readable citation."""
    parts = [f"{r.authors}, \"{r.title}\", {r.venue}"]
    if r.doi:
        parts.append(f"doi:{r.doi}")
    if r.arxiv:
        parts.append(f"arXiv:{r.arxiv}")
    if r.url and not r.doi:
        parts.append(r.url)
    s = ", ".join(parts)
    if r.specifics:
        s += f" [{r.specifics}]"
    return s + f" ({r.verified})"
