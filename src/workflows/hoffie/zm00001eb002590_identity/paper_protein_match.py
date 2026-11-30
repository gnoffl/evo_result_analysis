"""Compare the protein properties reported by Sun et al. 2025 (Agronomy 15:2240) for ZmEXPA6 with the candidate proteins."""
import os
from collections import Counter
from typing import Dict

from workflows.hoffie.zm00001eb002590_identity.characterize_locus import RESULTS, read_fasta

# Free amino acid formulas as (C, H, N, O, S); a peptide of n residues loses (n - 1) H2O.
AMINO_ACID_FORMULAS: Dict[str, tuple] = {
    "A": (3, 7, 1, 2, 0), "R": (6, 14, 4, 2, 0), "N": (4, 8, 2, 3, 0), "D": (4, 7, 1, 4, 0),
    "C": (3, 7, 1, 2, 1), "E": (5, 9, 1, 4, 0), "Q": (5, 10, 2, 3, 0), "G": (2, 5, 1, 2, 0),
    "H": (6, 9, 3, 2, 0), "I": (6, 13, 1, 2, 0), "L": (6, 13, 1, 2, 0), "K": (6, 14, 2, 2, 0),
    "M": (5, 11, 1, 2, 1), "F": (9, 11, 1, 2, 0), "P": (5, 9, 1, 2, 0), "S": (3, 7, 1, 3, 0),
    "T": (4, 9, 1, 3, 0), "W": (11, 12, 2, 2, 0), "Y": (9, 11, 1, 3, 0), "V": (5, 11, 1, 2, 0),
}
ELEMENTS = ("C", "H", "N", "O", "S")
# Average atomic masses as used by ExPASy ProtParam (Da)
ATOMIC_MASSES = {"C": 12.0107, "H": 1.00794, "N": 14.0067, "O": 15.9994, "S": 32.065}

PAPER = {"orf_bp": 837, "length_aa": 278, "mass_da": 30051.26,
         "formula": {"C": 1320, "H": 2079, "N": 391, "O": 386, "S": 14}}


def elemental_formula(protein: str) -> Dict[str, int]:
    """Atom counts of the linear peptide (no terminal stop)."""
    counts: Counter = Counter()
    for residue in protein:
        counts.update(dict(zip(ELEMENTS, AMINO_ACID_FORMULAS[residue])))
    counts["H"] -= 2 * (len(protein) - 1)
    counts["O"] -= len(protein) - 1
    return {element: counts[element] for element in ELEMENTS}


def average_mass(formula: Dict[str, int]) -> float:
    """Average molecular mass in Da."""
    return sum(ATOMIC_MASSES[element] * count for element, count in formula.items())


def main() -> None:
    lines = [f"Sun et al. 2025: ORF {PAPER['orf_bp']} bp, {PAPER['length_aa']} aa, {PAPER['mass_da']} Da, "
             + "".join(f"{element}{count}" for element, count in PAPER["formula"].items())]
    for name, protein in read_fasta(os.path.join(RESULTS, "proteins.fa")).items():
        formula = elemental_formula(protein)
        lines.append(f"{name}: ORF {3 * len(protein) + 3} bp, {len(protein)} aa, {average_mass(formula):.2f} Da, "
                     + "".join(f"{element}{count}" for element, count in formula.items())
                     + f", formula identical to paper: {formula == PAPER['formula']}")
    with open(os.path.join(RESULTS, "paper_protein_match.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
