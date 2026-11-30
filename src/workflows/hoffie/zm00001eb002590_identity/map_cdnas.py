"""Map the full-length cDNAs BT085933 (antisense ORF) and BT087507 (expansin) onto the B73 v5 locus by exact seed extension."""
import os
from typing import List, Tuple

from Bio.Seq import Seq
from pyfaidx import Fasta

from workflows.hoffie.zm00001eb002590_identity.characterize_locus import DOWNLOADS, GENOME, RESULTS, SEARCH_REGION, read_fasta

Block = Tuple[int, int, int, int, str]  # cDNA start, cDNA end (1-based), genome start, genome end, strand


def exact_blocks(cdna: str, region: str, offset: int, seed: int = 25) -> List[Block]:
    """Greedy exact-match blocks of `cdna` in `region` (which starts at genome position `offset`), either strand."""
    reverse_region = str(Seq(region).reverse_complement())
    blocks: List[Block] = []
    position = 0
    while position + seed <= len(cdna):
        kmer = cdna[position:position + seed]
        hit, strand, target = region.find(kmer), "+", region
        if hit < 0:
            hit, strand, target = reverse_region.find(kmer), "-", reverse_region
        if hit < 0:
            position += 1
            continue
        length = seed
        while position + length < len(cdna) and hit + length < len(target) and cdna[position + length] == target[hit + length]:
            length += 1
        if strand == "+":
            genome_start = offset + hit
        else:
            genome_start = offset + len(region) - (hit + length)
        blocks.append((position + 1, position + length, genome_start, genome_start + length - 1, strand))
        position += length
    return blocks


def splice_sites(region: str, offset: int, blocks: List[Block]) -> List[str]:
    """Donor...acceptor dinucleotides (transcript orientation) for every equivalent placement of each gap between blocks.

    Greedy extension puts each junction at its rightmost possible position; the junction can shift left as long
    as the base moved into the downstream exon equals the base it replaces, so all such placements are listed.
    """
    reverse_region = str(Seq(region).reverse_complement())
    sites = []
    for previous, current in zip(blocks, blocks[1:]):
        if previous[4] != current[4] or current[0] != previous[1] + 1:
            continue
        if previous[4] == "+":
            target, left_end, right_start = region, previous[3] - offset, current[2] - offset
        else:
            target = reverse_region
            left_end = offset + len(region) - 1 - previous[2]
            right_start = offset + len(region) - 1 - current[3]
        placements = []
        shift = 0
        while target[left_end - shift] == target[right_start - 1 - shift]:
            shift += 1
        for valid_shift in range(shift + 1):
            intron = target[left_end - valid_shift + 1:right_start - valid_shift]
            placements.append(f"{intron[:2]}...{intron[-2:]}")
        sites.append(f"gap {right_start - left_end - 1} bp, placements: {', '.join(placements)}")
    return sites


def main() -> None:
    region = str(Fasta(GENOME)["1"][SEARCH_REGION[0] - 1:SEARCH_REGION[1]]).upper()
    lines = []
    for name, cdna in read_fasta(os.path.join(DOWNLOADS, "api", "ncbi_nuccore_BT085933_BT087507.fa")).items():
        cdna = cdna.upper()
        blocks = exact_blocks(cdna, region, SEARCH_REGION[0])
        covered = sum(end - start + 1 for start, end, _, _, _ in blocks)
        lines.append(f"{name} ({len(cdna)} nt): {covered} nt in exact blocks")
        for cdna_start, cdna_end, genome_start, genome_end, strand in blocks:
            lines.append(f"  cDNA {cdna_start}-{cdna_end} -> chr1:{genome_start}-{genome_end} ({strand})")
        lines.extend(f"  {site}" for site in splice_sites(region, SEARCH_REGION[0], blocks))
    with open(os.path.join(RESULTS, "cdna_mapping.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
