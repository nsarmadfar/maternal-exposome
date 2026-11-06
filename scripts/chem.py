"""Masses of molecules, ions and isotopes.

Used by the simulation to place features at the right m/z, and by the
annotation step to match features back to chemicals. Both read the same
numbers, so a mistake here would not show up in the test. That is why the
masses are checked against published values in check_masses() below.
"""
import re

# Monoisotopic masses of the most abundant isotope of each element.
ELEMENT = {
    "C": 12.0,
    "H": 1.00782503207,
    "N": 14.0030740048,
    "O": 15.99491461956,
    "F": 18.99840322,
    "P": 30.97376163,
    "S": 31.97207100,
    "Cl": 34.96885268,
}
PROTON = 1.007276467
ELECTRON = 0.00054858
NA_ION = 22.98976928 - ELECTRON           # Na+
NH4_ION = 14.0030740048 + 4 * 1.00782503207 - ELECTRON
FORMATE_ION = 12.0 + 1.00782503207 + 2 * 15.99491461956 + ELECTRON  # HCOO-

C13_SHIFT = 13.0033548378 - 12.0          # one 13C instead of 12C
CL37_SHIFT = 36.96590259 - 34.96885268    # one 37Cl instead of 35Cl

# Ions that each platform gives for a molecule of mass M. LC-ESI makes
# protonated/deprotonated molecules and some adducts; GC with electron
# ionisation makes the radical cation of the molecule itself.
IONS = {
    "LC+": {"[M+H]+": PROTON, "[M+Na]+": NA_ION, "[M+NH4]+": NH4_ION},
    "LC-": {"[M-H]-": -PROTON, "[M+FA-H]-": FORMATE_ION},
    "GC": {"[M]+.": -ELECTRON},
}
MAIN_ION = {"LC+": "[M+H]+", "LC-": "[M-H]-", "GC": "[M]+."}


def parse_formula(formula):
    """'C8HF17O3S' -> {'C': 8, 'H': 1, 'F': 17, 'O': 3, 'S': 1}"""
    counts = {}
    for element, number in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        if element not in ELEMENT:
            raise ValueError(f"unknown element {element} in {formula}")
        counts[element] = counts.get(element, 0) + (int(number) if number else 1)
    return counts


def monoisotopic_mass(formula):
    return sum(ELEMENT[e] * n for e, n in parse_formula(formula).items())


def ion_masses(formula, platform):
    """All ions we expect to see for a molecule, with their m/z.

    Returns a list of (ion name, m/z). Besides the adducts this includes the
    13C isotope of the main ion and, for chlorinated molecules, the 37Cl
    isotope, which is large (about a third of the main peak per Cl atom) and
    usually shows up as its own feature.
    """
    mass = monoisotopic_mass(formula)
    out = [(name, mass + shift) for name, shift in IONS[platform].items()]
    main = mass + IONS[platform][MAIN_ION[platform]]
    out.append((MAIN_ION[platform] + " 13C", main + C13_SHIFT))
    if parse_formula(formula).get("Cl", 0) > 0:
        out.append((MAIN_ION[platform] + " 37Cl", main + CL37_SHIFT))
    return out


def ppm(observed, expected):
    return (observed - expected) / expected * 1e6


def check_masses():
    """Compare with m/z values reported in the literature (rounded to 4 decimals)."""
    known = [
        ("C8HF17O3S", "LC-", 498.9302),   # PFOS [M-H]-
        ("C8HF15O2", "LC-", 412.9664),    # PFOA [M-H]-
        ("C15H16O2", "LC-", 227.1078),    # BPA [M-H]-
        ("C8H10N4O2", "LC+", 195.0877),   # caffeine [M+H]+
        ("C10H12N2O", "LC+", 177.1022),   # cotinine [M+H]+
    ]
    for formula, platform, expected in known:
        got = monoisotopic_mass(formula) + IONS[platform][MAIN_ION[platform]]
        assert abs(ppm(got, expected)) < 2, (formula, got, expected)


if __name__ == "__main__":
    check_masses()
    print("masses agree with the literature values")
