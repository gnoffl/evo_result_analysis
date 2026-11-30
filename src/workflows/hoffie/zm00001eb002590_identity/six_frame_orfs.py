"""Stop codons and open reading frames in all six frames of the locus (union of Zm00001eb002580 and Zm00001eb002590)."""
import os
from typing import List, Tuple

from Bio.Seq import Seq
from pyfaidx import Fasta

from workflows.hoffie.zm00001eb002590_identity.characterize_locus import GENOME, RESULTS

LOCUS: Tuple[int, int] = (7298847, 7301595)  # chr1, 1-based inclusive
MIN_ORF_CODONS = 100
STOPS = ("TAA", "TAG", "TGA")

Orf = Tuple[int, int, int]  # 0-based start in strand sequence, 0-based exclusive end (incl. stop), protein length


def frame_orfs(sequence: str, frame: int, min_codons: int) -> List[Orf]:
    """ATG-to-stop ORFs of at least `min_codons` codons (stop excluded) in one frame; nested ATGs are not reported."""
    orfs: List[Orf] = []
    start = -1
    for position in range(frame, len(sequence) - 2, 3):
        codon = sequence[position:position + 3]
        if start < 0 and codon == "ATG":
            start = position
        elif start >= 0 and codon in STOPS:
            if (position - start) // 3 >= min_codons:
                orfs.append((start, position + 3, (position - start) // 3))
            start = -1
    return orfs


def stop_count(sequence: str, frame: int) -> int:
    """Number of stop codons in one frame."""
    return sum(sequence[position:position + 3] in STOPS for position in range(frame, len(sequence) - 2, 3))


def to_genome(start: int, end: int, strand: str, locus_start: int, locus_length: int) -> Tuple[int, int]:
    """Convert a 0-based half-open interval on the strand sequence to 1-based inclusive genome coordinates."""
    if strand == "+":
        return locus_start + start, locus_start + end - 1
    return locus_start + locus_length - end, locus_start + locus_length - 1 - start


def main() -> None:
    plus = str(Fasta(GENOME)["1"][LOCUS[0] - 1:LOCUS[1]]).upper()
    strands = {"+": plus, "-": str(Seq(plus).reverse_complement())}
    lines = [f"chr1:{LOCUS[0]}-{LOCUS[1]} ({len(plus)} bp); ORFs = ATG..stop, >= {MIN_ORF_CODONS} codons"]
    with open(os.path.join(RESULTS, "six_frame_locus.fa"), "w") as handle:
        handle.write(f">chr1_{LOCUS[0]}_{LOCUS[1]}_plus\n{plus}\n")
    for strand, sequence in strands.items():
        for frame in range(3):
            lines.append(f"strand {strand} frame {frame + 1}: {stop_count(sequence, frame)} stop codons")
            for start, end, length in frame_orfs(sequence, frame, MIN_ORF_CODONS):
                genome_start, genome_end = to_genome(start, end, strand, LOCUS[0], len(plus))
                lines.append(f"  ORF chr1:{genome_start}-{genome_end} ({strand}), {length} aa")
    with open(os.path.join(RESULTS, "six_frame_orfs.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
