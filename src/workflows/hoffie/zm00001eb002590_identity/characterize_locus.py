"""Translate Zm00001eb002590 and the sense-strand expansin from the local B73 v5 genome, and map the optimised window onto both."""
import gzip
import os
from typing import Dict, List, Tuple

from Bio.Seq import Seq
from pyfaidx import Fasta

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = "/home/gernot/ARCitect/ARCs/genRE/assays/Gene_Data/dataset"
GENOME = f"{DATASET}/genomes/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa"
WINDOW_FASTA = "/home/gernot/Code/PhD_Code/Evolution/data/collabs/hoffie/zea_goi_3.fa"
WINDOW_HEADER = "1_Zm00001eb002590_gene:7300989-7298971"
DOWNLOADS = os.path.join(HERE, "downloads")
RESULTS = os.path.join(HERE, "results")

Interval = Tuple[int, int]  # 1-based, inclusive

# CDS coordinates on chr1, copied from the annotation lines printed by inspect_annotations.sh
CDS_002590: List[Interval] = [(7299446, 7300408)]  # Ensembl 52 GTF, minus strand, includes stop codon
CDS_EXPANSIN: List[Interval] = [(7299014, 7299161), (7299245, 7299533), (7299637, 7299781), (7299929, 7300183)]  # RefSeq NP_001288686.1, plus strand
EXONS_EXPANSIN_ENSEMBL_T001: List[Interval] = [(7298847, 7299161), (7299245, 7299533), (7299637, 7299781), (7299929, 7301595)]  # Zm00001eb002580_T001, plus strand

SEARCH_REGION: Interval = (7280001, 7320000)


def splice(chromosome: str, exons: List[Interval], strand: str, offset: int = 1) -> str:
    """Concatenate exon sequences in transcript orientation; `chromosome` starts at genome position `offset`."""
    sequence = "".join(chromosome[start - offset:end - offset + 1] for start, end in sorted(exons))
    return sequence if strand == "+" else str(Seq(sequence).reverse_complement())


def overlap_bp(first: List[Interval], second: List[Interval]) -> int:
    """Number of genome positions covered by both interval lists."""
    return sum(max(0, min(a_end, b_end) - max(a_start, b_start) + 1)
               for a_start, a_end in first for b_start, b_end in second)


def locate_blocks(region: str, window: str, offset: int) -> List[Tuple[int, int, str]]:
    """Genome coordinates and strand of each N-separated block of `window` inside `region`, which starts at `offset`."""
    located = []
    for block in [part for part in window.split("N") if part]:
        for strand, query in (("+", block), ("-", str(Seq(block).reverse_complement()))):
            position = region.find(query)
            if position >= 0:
                assert region.find(query, position + 1) < 0, "block occurs twice in the search region"
                located.append((offset + position, offset + position + len(block) - 1, strand))
    return located


def read_fasta(path: str) -> Dict[str, str]:
    """Header (first word) -> sequence, for plain or gzipped FASTA."""
    opener = gzip.open if path.endswith(".gz") else open
    records: Dict[str, str] = {}
    name = ""
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                name = line[1:].split()[0]
                records[name] = ""
            else:
                records[name] += line.strip()
    return records


def main() -> None:
    os.makedirs(RESULTS, exist_ok=True)
    region = str(Fasta(GENOME)["1"][SEARCH_REGION[0] - 1:SEARCH_REGION[1]]).upper()
    offset = SEARCH_REGION[0]

    cds_002590 = splice(region, CDS_002590, "-", offset)
    cds_expansin = splice(region, CDS_EXPANSIN, "+", offset)
    proteins = {
        "Zm00001eb002590_local_translation": str(Seq(cds_002590).translate()),
        "NP_001288686.1_expansin_local_translation": str(Seq(cds_expansin).translate()),
    }
    maizegdb_v5 = read_fasta(f"{DOWNLOADS}/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.protein.fa.gz")
    maizegdb_v4 = read_fasta(f"{DOWNLOADS}/Zm-B73-REFERENCE-GRAMENE-4.0_Zm00001d.2.protein.fa.gz")
    proteins["Zm00001eb002590_P001_MaizeGDB_v5"] = maizegdb_v5["Zm00001eb002590_P001"]
    proteins["Zm00001d027520_P001_MaizeGDB_v4_expa6"] = maizegdb_v4["Zm00001d027520_P001"]

    with open(os.path.join(RESULTS, "proteins.fa"), "w") as handle:
        for name, sequence in proteins.items():
            handle.write(f">{name}\n{sequence.rstrip('*')}\n")

    window = read_fasta(WINDOW_FASTA)[WINDOW_HEADER].upper()
    blocks = locate_blocks(region, window, offset)
    block_intervals = [(start, end) for start, end, _ in blocks]

    lines = [
        f"Zm00001eb002590 CDS: {len(cds_002590)} nt, start {cds_002590[:3]}, stop {cds_002590[-3:]}, "
        f"internal stops {proteins['Zm00001eb002590_local_translation'][:-1].count('*')}",
        f"Expansin (NP_001288686.1) CDS: {len(cds_expansin)} nt, start {cds_expansin[:3]}, stop {cds_expansin[-3:]}, "
        f"internal stops {proteins['NP_001288686.1_expansin_local_translation'][:-1].count('*')}",
        "",
        "Identity of protein sequences (exact string equality, terminal stop removed):",
        f"  local 002590 == MaizeGDB v5 Zm00001eb002590_P001: "
        f"{proteins['Zm00001eb002590_local_translation'].rstrip('*') == proteins['Zm00001eb002590_P001_MaizeGDB_v5'].rstrip('*')}",
        f"  local expansin == MaizeGDB v4 Zm00001d027520_P001 (expa6): "
        f"{proteins['NP_001288686.1_expansin_local_translation'].rstrip('*') == proteins['Zm00001d027520_P001_MaizeGDB_v4_expa6'].rstrip('*')}",
        "",
        f"Overlap 002590 CDS (minus) with expansin CDS (plus): {overlap_bp(CDS_002590, CDS_EXPANSIN)} of {len(cds_002590)} bp",
        "",
        f"Optimised window {WINDOW_HEADER} ({len(window)} nt incl. N spacer), blocks located in the genome:",
    ]
    for start, end, strand in blocks:
        lines.append(f"  chr1:{start}-{end} ({strand}), {end - start + 1} bp; "
                     f"overlaps expansin CDS {overlap_bp([(start, end)], CDS_EXPANSIN)} bp, "
                     f"expansin exons (Ensembl 002580_T001) {overlap_bp([(start, end)], EXONS_EXPANSIN_ENSEMBL_T001)} bp")
    lines.append(f"  total window bp located: {sum(end - start + 1 for start, end in block_intervals)} "
                 f"of {len(window.replace('N', ''))} non-N bp")

    with open(os.path.join(RESULTS, "locus_summary.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
