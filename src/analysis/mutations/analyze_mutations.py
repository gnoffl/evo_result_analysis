import math
from typing import Dict, List, Optional, Tuple
from collections import Counter
from matplotlib import colors
from itertools import accumulate
import numpy as np
from analysis.mutations.summarize_mutations import MutationsGene
import os
import json
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse
from datetime import datetime

from analysis.mutations.summarize_mutations import MutatedSequence
from analysis.utils.io import print_section_header, print_subsection, print_status


COLORS = {"A": "green", "C": "blue", "G": "orange", "T": "red", "Sum": "black"}

def count_mutations_single_gene(pareto_front: List[MutatedSequence]) -> Tuple[List[int], List[int]]:
    mutation_counts = {}
    individual_mutation_counts = []
    for individual in pareto_front:
        individual_mutation_counts.append(len(individual.mutations))
        for pos, ref, mut in individual.mutations:
            mutation_counts[str(pos) + str(mut)] = mutation_counts.get(str(pos) + str(mut), 0) + 1
    # print mutation counts sorted by frequency
    # sorted_mutations = sorted(mutation_counts.items(), key=lambda x: x[1], reverse=False)
    # print(f"Mutations for gene {gene_name} in generation {generation}:")
    # for mutation, count in sorted_mutations:
    #     print(f"Mutation: {mutation}, Count: {count}")
    return list(mutation_counts.values()), sorted(individual_mutation_counts, reverse=True)


def count_mutations_all_genes(mutation_data_path: str, generation: int = 1999) -> Dict[str, Tuple[List[int], List[int]]]:
    with open(mutation_data_path, 'r') as f:
        mutation_data = json.load(f)
    mutation_counts = {}
    for gene_name in mutation_data.keys():
        try:
            data_for_all_generations = MutationsGene.from_dict(mutation_data[gene_name])
            counts, individual_mutation_counts = count_mutations_single_gene(data_for_all_generations.generation_dict[generation])
            mutation_counts[gene_name] = (counts, individual_mutation_counts)
        except KeyError as e:
            print(f"Skipping {gene_name}: {e}")
    return mutation_counts


def calculate_mutation_stats(mutation_data_path: str, generation: int = 1999) -> Tuple[List[Tuple[str, int, int]], float, float, float, float, np.ndarray]:
    mutation_counts = count_mutations_all_genes(mutation_data_path=mutation_data_path, generation=generation)
    sorted_by_count = sorted([(gene, max(counts), len(individual_mutation_counts)) for gene, (counts, individual_mutation_counts) in mutation_counts.items()], key=lambda x: x[1], reverse=False)
    counts = np.array([max_count for _, max_count, _ in sorted_by_count])
    n_individuals = np.array([n_individuals for _, _, n_individuals in sorted_by_count])
    ratios = counts / (n_individuals - 1)
    average_max_count = np.mean(counts)
    average_n_individuals = np.mean(n_individuals)
    std_max_count = np.std(counts)
    std_n_individuals = np.std(n_individuals)
    return sorted_by_count, float(average_max_count), float(std_max_count), float(average_n_individuals), float(std_n_individuals), ratios


def print_mutation_stats(mutation_data_path: str, generation: int = 1999) -> None:
    sorted_by_count, average_max_count, std_max_count, average_n_individuals, std_n_individuals, ratios = calculate_mutation_stats(mutation_data_path=mutation_data_path, generation=generation)
    print(f"max max_count: {sorted_by_count[-1][1]} for gene {sorted_by_count[-1][0]} with {sorted_by_count[-1][2]} individuals")
    print(f"min max_count: {sorted_by_count[0][1]} for gene {sorted_by_count[0][0]} with {sorted_by_count[0][2]} individuals")
    print(f"Average max count: {average_max_count}, Std: {std_max_count}")
    print(f"Average number of individuals: {average_n_individuals}, Std: {std_n_individuals}")
    print(f"Average ratio of max count to number of individuals: {np.mean(ratios)}, Std: {np.std(ratios)}")


def create_ideal_distribution(individual_mutation_counts: List[int], target_length: int) -> np.ndarray:
    """Create an ideal distribution of mutations meaning that all individuals have the maximum possible overlap in mutations.

    Args:
        individual_mutation_counts (List[int]): List of mutation counts for each individual.
        target_length (int): Target length for the distribution.

    Returns:
        np.ndarray: Ideal distribution of mutations.
    """
    output = np.zeros(target_length, dtype=int)
    for i in range(len(individual_mutation_counts)):
        current_mutation_count = individual_mutation_counts[i]
        output[:current_mutation_count] += 1
    return output


def create_worst_case_distribution(mutation_counts, mutable_positions):
    n_mutations_total = sum(mutation_counts)
    possible_number_of_mutations = 3 * mutable_positions
    worst_case_base = n_mutations_total // possible_number_of_mutations
    remainder = n_mutations_total % possible_number_of_mutations
    worst_case_distribution = [worst_case_base + 1] * remainder
    if worst_case_base > 0:
        worst_case_distribution.extend([worst_case_base] * (possible_number_of_mutations - remainder))
    worst_case_distribution = np.array(worst_case_distribution)
    return worst_case_distribution


def calculate_conservation_statistic(mutation_counts: List[int], individual_mutation_counts: List[int], mutable_positions: int) -> float:
    """Calculate a conservation statistic based on mutation counts.
    
    Args:
        mutation_counts (List[int]): List of mutation counts for each gene.
        individual_mutation_counts (List[int]): List of mutation counts for each individual of the current pareto front / gene.
        sequence_length (int): Length of the sequence.

    Returns:
        float: Conservation statistic.
    """
    sorted_mutation_counts = sorted(mutation_counts, reverse=True)
    worst_case_distribution = create_worst_case_distribution(mutation_counts, mutable_positions)
    ideal_distribution = create_ideal_distribution(individual_mutation_counts, len(worst_case_distribution))
    if np.array_equal(ideal_distribution, worst_case_distribution):
        return 1.0
    mutation_count_distribution = np.zeros(len(worst_case_distribution), dtype=int)
    mutation_count_distribution[:len(sorted_mutation_counts)] = sorted_mutation_counts

    difference_current_dist = np.abs(ideal_distribution - mutation_count_distribution).sum()
    difference_worst_case_dist = np.abs(ideal_distribution - worst_case_distribution).sum()
    stat = 1 - (difference_current_dist / difference_worst_case_dist)
    return stat


def calc_conservation_stat_stats(conservation_stats: Dict[str, float]) -> Tuple[float, float, str, str, float, float]:
    #get min, max avg and std of conservation statistics with corresponding gene each
    min_stat, max_stat = 1, 0
    min_gene, max_gene = "", ""

    for gene, stat in conservation_stats.items():
        if stat < min_stat:
            min_stat = stat
            min_gene = gene
        if stat > max_stat:
            max_stat = stat
            max_gene = gene
            
    avg_stat = np.mean(list(conservation_stats.values()))
    std_stat = np.std(list(conservation_stats.values()))
    return min_stat, max_stat, min_gene, max_gene, float(avg_stat), float(std_stat)


def calculate_conservation_statistics(mutation_data_path: str, name: str, generation: int = 1999, mutable_positions: int = 3000, output_folder: str = ".") -> Dict[str, float]:
    """Calculate conservation statistics for all genes in the mutation data.
    
    Args:
        mutation_data_path (str): Path to the mutation data JSON file.
        generation (int): Generation to analyze. Defaults to 1999.
        mutable_positions (int): Number of positions in which mutations can occur. Defaults to 3000.

    Returns:
        Dict[str, float]: Dictionary with gene names as keys and conservation statistics as values.
    """
    mutation_counts = count_mutations_all_genes(mutation_data_path=mutation_data_path, generation=generation)
    conservation_stats = {}
    for gene_name, (counts, individual_mutation_counts) in mutation_counts.items():
        conservation_stat = calculate_conservation_statistic(counts, individual_mutation_counts, mutable_positions)
        conservation_stats[gene_name] = conservation_stat
    
    min_stat, max_stat, min_gene, max_gene, avg_stat, std_stat = calc_conservation_stat_stats(conservation_stats)
    print(f"Conservation statistics for generation {generation}:")
    print(f"Min: {min_stat} ({min_gene})\nMax: {max_stat} ({max_gene})\nAvg: {avg_stat}\nStd: {std_stat}")
    with open(os.path.join(output_folder, f"conservation_statistics_{name}_gen_{generation}.json"), 'w') as f:
        json.dump(conservation_stats, f, indent=2)
    return conservation_stats


def plot_dict_as_stacked_bars(data_dict: Dict, title: str, xlabel: str, ylabel: str, file_path: Optional[str] = None, titles: bool = True, ax: Optional[plt.Axes] = None):
    """Plot mutations from data_dict as stacked histogram.

    Args:
        data_dict (Dict): Dictionary containing mutation data.
        title (str): Title for the plot.
        xlabel (str): Label for x-axis.
        ylabel (str): Label for y-axis.
        file_path (Optional[str]): Filename for the output file. Required when
            ``ax`` is None (standalone mode); ignored when ``ax`` is given.
        titles (bool): Whether to draw the plot title.
        ax (Optional[plt.Axes]): Axes to draw onto. When None, a standalone
            figure is created and saved to ``file_path`` (unchanged behaviour).
            When given, the plot is drawn onto ``ax`` and nothing is saved.
    """
    # plot mutations from from_dict as stacked histogram
    # for each mutation number, a stacked bar should appear showing the different mutations in different colors
    own_figure = ax is None
    if own_figure and (file_path is None or not file_path):
        raise ValueError("file_path must be provided when ax is None (standalone mode).")

    x_labels = sorted(data_dict.keys())
    bottom_line = np.zeros(len(x_labels))

    letter_counts_from = {
        'A': np.array([data_dict[x].get("A", 0) for x in x_labels]),
        'C': np.array([data_dict[x].get("C", 0) for x in x_labels]),
        'G': np.array([data_dict[x].get("G", 0) for x in x_labels]),
        'T': np.array([data_dict[x].get("T", 0) for x in x_labels])
    }

    if own_figure:
        plt.clf()
        fig, ax = plt.subplots()
    for letter, counts in letter_counts_from.items():
        ax.bar(x_labels, counts, bottom=bottom_line, label=letter, color=COLORS[letter])
        bottom_line += counts

    ax.legend()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if titles:
        ax.set_title(title)
    if own_figure:
        plt.savefig(file_path, dpi=300, bbox_inches='tight')

def rolling_window_curves(data_dict: Dict, window_size: int, plot_sum: bool = False) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Rolling mean per base over the 3020 bp frame, NaN where a window overlaps the central 20 bp padding.

    Args:
        data_dict: {position: {base: count}}; missing positions/bases count as 0.
        plot_sum: Also return the "Sum" curve over A/C/G/T.

    Returns:
        (window centre positions, {"A"/"C"/"G"/"T"[/"Sum"]: rolling mean}), arrays of length 3020 - window_size + 1.
    """
    SEQUENCE_LENGTH = 3020
    PADDING = 20
    results = {
        "A": np.empty(SEQUENCE_LENGTH),
        "C": np.empty(SEQUENCE_LENGTH),
        "G": np.empty(SEQUENCE_LENGTH),
        "T": np.empty(SEQUENCE_LENGTH)
    }
    for letter in results.keys():
        counts = np.array([data_dict.get(x, {}).get(letter, 0) for x in range(SEQUENCE_LENGTH)])
        rolling_mean = np.convolve(counts, np.ones(window_size)/window_size, mode='valid')
        results[letter] = rolling_mean
    valid_length = len(results["A"])
    if plot_sum:
        results["Sum"] = np.sum([results[letter] for letter in ["A", "C", "G", "T"]], axis=0)
    cutoff = window_size / 2 - 0.5
    indexes = np.arange(valid_length) + cutoff
    # cut out the area in the middle of the array that is not valid
    start = math.ceil((valid_length - PADDING) // 2 - cutoff)
    end = math.ceil((valid_length + PADDING) // 2 + cutoff)
    results = {letter: np.concatenate((values[:start], np.array([np.nan]* (end - start)), values[end:])) for letter, values in results.items()}
    return indexes, results


def make_line_plot_rolling_window(data_dict: Dict, name: str, output_format: str, window_size: int = 11, output_folder: str = ".", titles: bool = True, ax: Optional[plt.Axes] = None, plot_sum: bool = True):
    """Create a rolling window line plot of mutations.

    Args:
        data_dict (Dict): Dictionary containing mutation data.
        name (str): Name to distinguish the output file.
        window_size (int): Size of the rolling window. Defaults to 11.
        output_folder (str): Path to the output folder for saving results. Defaults to ".".
        titles (bool): Whether to draw the plot title.
        ax (Optional[plt.Axes]): Axes to draw onto. When None, a standalone
            figure is created and saved (unchanged behaviour); when given, the
            plot is drawn onto ``ax`` and nothing is saved.
        plot_sum (bool): Whether to draw the black "Sum" line (total over all
            nucleotides). Defaults to True. For a net-change ("diff") input the
            sum is identically zero and carries no information, so callers pass
            False to plot only the four nucleotide lines.
    """
    indexes, results = rolling_window_curves(data_dict, window_size, plot_sum)

    if name.endswith("_to"):
        title = "Introduced Nucleotides"
    elif name.endswith("_from"):
        title = "Removed Nucleotides"
    elif name.endswith("_diff"):
        title = "Net Change in Nucleotides"
    else:
        title = ""
    # title = f'Rolling Mean of Mutations for {name}; Window Size: {window_size}'
    own_figure = ax is None
    if own_figure:
        plt.clf()
        fig, ax = plt.subplots(figsize=(8, 5.333))
    for letter, values in results.items():
        ax.plot(indexes, values, label=letter, color=COLORS[letter])
    ax.set_xlabel('Position in Sequence')
    ax.set_ylabel('Frequency')
    if titles:
        ax.set_title(title)
    ax.set_xticks([0, 500, 1000, 1500, 2000, 2500, 3000])
    ax.set_xticklabels([0, 500, "1000\nTSS", 1500, "2000\nTTS", 2500, 3000])
    ax.grid()
    ax.legend()
    if own_figure:
        ax.xaxis.label.set_fontsize(13)
        ax.yaxis.label.set_fontsize(13)
        if titles:
            ax.title.set_fontsize(15)
        ax.tick_params(labelsize=12)
        ax.legend(fontsize=12)
        plt.savefig(os.path.join(output_folder, f"rolling_mean_mutations_{name}_{window_size}.{output_format}"), dpi=300, bbox_inches='tight')
        

def plot_hist_half_max_mutations_stacked(mutation_data_path: str, name: str, output_format: str, output_folder: str = ".", titles: bool = True):
    """Generate stacked histogram of mutations at half max fitness.
    
    Args:
        mutation_data_path (str): Path to the mutation data JSON file.
        name (str): Name to distinguish output files.
        output_folder (str): Path to the output folder for saving results. Defaults to ".".
    """
    from_dict, to_dict = {}, {}
    with open(mutation_data_path, 'r') as f:
        mutation_data = json.load(f)
    for gene, data in tqdm(mutation_data.items(), desc="Processing genes"):
        generation_mutations = MutationsGene.from_dict(data)
        generations = sorted([int(gen) for gen in generation_mutations.generation_dict.keys()])
        final_generation = generations[-1]
        initial_fit, optimal_fit_generation = generation_mutations.get_init_and_optimal_fitness_generation(final_generation)
        half_max_fitness = (initial_fit + optimal_fit_generation) / 2.0
        half_max_seq = generation_mutations.get_equal_or_next_closest_fitness(final_generation, half_max_fitness)
        half_max_mut = half_max_seq.get_mutation_number()
        for position, ref_base, mut_base in half_max_seq.mutations:
            mut_dict_from = from_dict.setdefault(half_max_mut, {})     
            mut_dict_from[ref_base] = mut_dict_from.get(ref_base, 0) + 1
            mut_dict_to = to_dict.setdefault(half_max_mut, {})
            mut_dict_to[mut_base] = mut_dict_to.get(mut_base, 0) + 1
    # plot mutations from from_dict as stacked histogram 
    # for each mutation number, a stacked bar should appear showing the different mutations in different colors
    plot_dict_as_stacked_bars(from_dict,
                              title=f'Histogram of Mutations at Half Max Fitness for {name} (From)',
                              xlabel='Mutations at Half Max Fitness',
                              ylabel='Frequency',
                              file_path=os.path.join(output_folder, f"hist_half_max_mutations_stacked_{name}_from.{output_format}"),
                              titles=titles)
    # plot mutations from to_dict as stacked histogram
    # for each mutation number, a stacked bar should appear showing the different mutations in different colors
    plot_dict_as_stacked_bars(to_dict,
                              title=f'Histogram of Mutations at Half Max Fitness for {name} (To)',
                              xlabel='Mutations at Half Max Fitness',
                              ylabel='Frequency',
                              file_path=os.path.join(output_folder, f"hist_half_max_mutations_stacked_{name}_to.{output_format}"),
                              titles=titles)


def plot_mutations_location(mutation_data_path: str, name: str, output_format: str, window_size: int = 11, plot_stacked: bool = True, plot_rolling: bool = True, output_folder: str = ".", titles: bool = True):
    """Generate mutation location plots.
    
    Args:
        mutation_data_path (str): Path to the mutation data JSON file.
        name (str): Name to distinguish output files.
        window_size (int): Window size for rolling mean plots. Defaults to 11.
        plot_stacked (bool): Whether to generate stacked bar plots. Defaults to True.
        plot_rolling (bool): Whether to generate rolling window plots. Defaults to True.
        output_folder (str): Path to the output folder for saving results. Defaults to ".".
    """
    if not plot_stacked and not plot_rolling:
        raise ValueError("At least one of plot_stacked or plot_rolling must be True.")
    from_dict, to_dict, diff_dict = calculate_positional_nucleotide_change(mutation_data_path)

    if plot_stacked:
        plot_dict_as_stacked_bars(from_dict,
                                  title=f'Histogram of Mutations Location for {name} (From)',
                                  xlabel='Position',
                                  ylabel='Frequency',
                                  file_path=os.path.join(output_folder, f"hist_mutations_location_stacked_{name}_from.{output_format}"),
                                  titles=titles)
        plot_dict_as_stacked_bars(to_dict,
                                  title=f'Histogram of Mutations Location for {name} (To)',
                                  xlabel='Position',
                                  ylabel='Frequency',
                                  file_path=os.path.join(output_folder, f"hist_mutations_location_stacked_{name}_to.{output_format}"),
                                  titles=titles)
        plot_dict_as_stacked_bars(diff_dict,
                                  title=f'Histogram of Mutations Location for {name} (Diff)',
                                  xlabel='Position',
                                  ylabel='Frequency',
                                  file_path=os.path.join(output_folder, f"hist_mutations_location_stacked_{name}_diff.{output_format}"),
                                  titles=titles)
    
    if plot_rolling:
        make_line_plot_rolling_window(from_dict, f"{name}_from", output_format=output_format, window_size=window_size, output_folder=output_folder, titles=titles)
        make_line_plot_rolling_window(to_dict, f"{name}_to", output_format=output_format, window_size=window_size, output_folder=output_folder, titles=titles)
        # The net-change ("diff") sum is identically zero, so drop the Sum line.
        make_line_plot_rolling_window(diff_dict, f"{name}_diff", output_format=output_format, window_size=window_size, output_folder=output_folder, titles=titles, plot_sum=False)


def calculate_positional_nucleotide_change(
    mutation_data_path: str,
) -> Tuple[Dict[int, Dict[str, int]], Dict[int, Dict[str, int]], Dict[int, Dict[str, int]]]:
    """Count per-position nucleotide changes across all genes.

    For each gene the final generation's max-fitness sequence is used. Every
    mutation removes its reference base at a position and introduces its mutant
    base there. The three returned mappings are keyed by sequence position:

    - ``from_dict``: how often each base was removed at that position,
    - ``to_dict``: how often each base was introduced at that position,
    - ``diff_dict``: the net change (introduced minus removed) for A, C, G, T.

    Args:
        mutation_data_path (str): Path to the mutation data JSON file.

    Returns:
        Tuple of ``(from_dict, to_dict, diff_dict)``.
    """
    from_dict: Dict[int, Dict[str, int]] = {}
    to_dict: Dict[int, Dict[str, int]] = {}
    with open(mutation_data_path, 'r') as f:
        mutation_data = json.load(f)
    for gene, data in tqdm(mutation_data.items(), desc="Processing genes"):
        generation_mutations = MutationsGene.from_dict(data)
        generations = sorted([int(gen) for gen in generation_mutations.generation_dict.keys()])
        final_generation = generations[-1]
        min_fit, max_fit = generation_mutations.get_init_and_optimal_fitness_generation(final_generation)
        max_seq = generation_mutations.get_equal_or_next_closest_fitness(final_generation, max_fit)
        for position, ref_base, mut_base in max_seq.mutations:
            mut_dict_from = from_dict.setdefault(position, {})
            mut_dict_from[ref_base] = mut_dict_from.get(ref_base, 0) + 1
            mut_dict_to = to_dict.setdefault(position, {})
            mut_dict_to[mut_base] = mut_dict_to.get(mut_base, 0) + 1

    diff_dict = {
        position: {base: to_dict[position].get(base, 0) - from_dict[position].get(base, 0) for base in ["A", "C", "G", "T"]} for position in from_dict.keys()
    }
    return from_dict, to_dict, diff_dict


def plot_hist_mutation_conservation(mutation_data_path: str, name: str, output_format: str, generation: int = 1999, mutable_positions: int = 3000, output_folder: str = ".", titles: bool = True, ax: Optional[plt.Axes] = None) -> None:
    out_path = os.path.join(output_folder, f"conservation_statistics_{name}_gen_{generation}.json")
    if os.path.isfile(out_path):
        with open(out_path, 'r') as f:
            conservation_stats = json.load(f)
    else:
        conservation_stats = calculate_conservation_statistics(mutation_data_path=mutation_data_path, name=name, generation=generation, mutable_positions=mutable_positions, output_folder=output_folder)

    stats = list(conservation_stats.values())

    # Create the histogram
    own_figure = ax is None
    if own_figure:
        fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(stats, bins=30, range=(0, 1))
    ax.set_xlabel('Conservation Statistic')
    ax.set_ylabel('Frequency')
    if titles:
        ax.set_title(f'Conservation Statistics for {name} at Generation {generation}')
    if own_figure:
        plt.savefig(os.path.join(output_folder, f"hist_mutation_conservation_{name}_gen_{generation}.{output_format}"), dpi=300, bbox_inches='tight')


def calculate_mutation_distances_single_gene(mutations: List[int]) -> Counter:
    mutation_locations = sorted(mutations)
    mutation_distances = np.diff(mutation_locations)  # This calculates consecutive differences
    distance_counts = Counter(mutation_distances)
    return distance_counts


def load_mutation_data(mutation_data_path: str) -> Dict[str, MutationsGene]:
    with open(mutation_data_path, 'r') as f:
        mutation_data = json.load(f)
    loaded = {gene: MutationsGene.from_dict(data) for gene, data in mutation_data.items()}
    return loaded


def analyze_mutation_distances(mutation_data: Dict[str, MutationsGene], output_folder: str, name: str) -> None:
    start_mins, end_maxs, max_spans, starts_90, ends_90, starts_50, ends_50, spans_90, spans_50 = [], [], [], [], [], [], [], [], []
    for gene, generation_mutations in mutation_data.items():
        generations = sorted([int(gen) for gen in generation_mutations.generation_dict.keys()])
        final_generation = generations[-1]
        min_fit, max_fit = generation_mutations.get_init_and_optimal_fitness_generation(final_generation)
        max_seq = generation_mutations.get_equal_or_next_closest_fitness(final_generation, max_fit)
        start_min, end_max, start_90, end_90, start_50, end_50 = analyze_range_single_gene([pos for pos, _, _ in max_seq.mutations])
        starts_90.append(start_90)
        ends_90.append(end_90)
        starts_50.append(start_50)
        ends_50.append(end_50)
        start_mins.append(start_min)
        end_maxs.append(end_max)
        spans_90.append(end_90 - start_90 + 1)
        spans_50.append(end_50 - start_50 + 1)
        max_spans.append(end_max - start_min + 1)
    start_mins, end_maxs, max_spans, starts_90, ends_90, spans_90, starts_50, ends_50, spans_50 = np.array(start_mins), np.array(end_maxs), np.array(max_spans), np.array(starts_90), np.array(ends_90), np.array(spans_90), np.array(starts_50), np.array(ends_50), np.array(spans_50)
    with open(os.path.join(output_folder, f"mutation_ranges_{name}.txt"), 'w') as f:
        f.write(f"First mutation: Mean={np.mean(start_mins)}, Std={np.std(start_mins)}, Min={np.min(start_mins)}, Max={np.max(start_mins)}\n")
        f.write(f"Last mutation: Mean={np.mean(end_maxs)}, Std={np.std(end_maxs)}, Min={np.min(end_maxs)}, Max={np.max(end_maxs)}\n")
        f.write(f"Max span: Mean={np.mean(max_spans)}, Std={np.std(max_spans)}, Min={np.min(max_spans)}, Max={np.max(max_spans)}\n")
        f.write(f"90% quantile start: Mean={np.mean(starts_90)}, Std={np.std(starts_90)}, Min={np.min(starts_90)}, Max={np.max(starts_90)}\n")
        f.write(f"90% quantile end: Mean={np.mean(ends_90)}, Std={np.std(ends_90)}, Min={np.min(ends_90)}, Max={np.max(ends_90)}\n")
        f.write(f"90% quantile span: Mean={np.mean(spans_90)}, Std={np.std(spans_90)}, Min={np.min(spans_90)}, Max={np.max(spans_90)}\n")
        f.write(f"50% quantile start: Mean={np.mean(starts_50)}, Std={np.std(starts_50)}, Min={np.min(starts_50)}, Max={np.max(starts_50)}\n")
        f.write(f"50% quantile end: Mean={np.mean(ends_50)}, Std={np.std(ends_50)}, Min={np.min(ends_50)}, Max={np.max(ends_50)}\n")
        f.write(f"50% quantile span: Mean={np.mean(spans_50)}, Std={np.std(spans_50)}, Min={np.min(spans_50)}, Max={np.max(spans_50)}\n")

def calculate_mutation_distances(mutation_data: Dict[str, MutationsGene]) -> Counter:
    distances_distribution = Counter()
    for gene, generation_mutations in mutation_data.items():
        generations = sorted([int(gen) for gen in generation_mutations.generation_dict.keys()])
        final_generation = generations[-1]
        min_fit, max_fit = generation_mutations.get_init_and_optimal_fitness_generation(final_generation)
        max_seq = generation_mutations.get_equal_or_next_closest_fitness(final_generation, max_fit)
        single_gene_distance_counts = calculate_mutation_distances_single_gene([pos for pos, _, _ in max_seq.mutations])
        distances_distribution += single_gene_distance_counts
    return distances_distribution


def get_random_mutation_distributions(mutable_positions: int = 3000, num_samples: int = 10000) -> Counter:
    choose_from = [i for i in range(mutable_positions)]
    random_numbers = [np.random.choice(choose_from, size=90, replace=False) for _ in range(num_samples)]
    counters = []
    for positions in random_numbers:
        distance_counts = calculate_mutation_distances_single_gene(list(positions))
        counters.append(distance_counts)
    keys = {k for counter in counters for k in counter.keys()}
    summed = {k: sum([counter.get(k, 0) for counter in counters]) for k in keys}
    return Counter(summed)

def analyze_range_single_gene(mutations: List[int]) -> Tuple[int, int, int, int, int, int]:
    mutation_locations = sorted(mutations)
    length = len(mutation_locations)
    quantile_90 = math.ceil(0.9 * length)
    quantile_50 = math.ceil(0.5 * length)
    first, last = 0, len(mutation_locations) - 1
    min_first, max_last = mutation_locations[first], mutation_locations[last]
    contained = length
    start_90, end_90, start_50, end_50 = None, None, None, None
    while True:
        if contained == quantile_90:
            start_90, end_90 = mutation_locations[first], mutation_locations[last]
        if contained == quantile_50:
            start_50, end_50 = mutation_locations[first], mutation_locations[last]
            break
        if contained <= 0:
            raise ValueError("Could not find spans for quantiles.")
        front_gap = mutation_locations[first + 1] - mutation_locations[first]
        back_gap = mutation_locations[last] - mutation_locations[last - 1]
        if front_gap >= back_gap:
            first += 1
        else:
            last -= 1
        contained -= 1
    return min_first, max_last, start_90, end_90, start_50, end_50 #type: ignore

def plot_mutation_distances(mutation_data_path: str, name: str, output_format: str, output_folder: str, titles: bool = True) -> None:
    # random_distribution = get_random_mutation_distributions()
    mutation_data = load_mutation_data(mutation_data_path)
    analyze_mutation_distances(mutation_data, output_folder, name)
    distances_distribution = calculate_mutation_distances(mutation_data)
    distances = sorted(distances_distribution.keys())
    counts = [distances_distribution[dist] for dist in distances]
    plot_dist_hist(name=name, output_folder=output_folder, distances=distances, counts=counts, output_format=output_format, titles=titles) # , random_distribution)
    # random_distribution_short = Counter({dist: count for dist, count in random_distribution.items() if dist <= 200})
    smaller_distances = [dist for dist in distances if dist <= 200]
    smaller_counts = [distances_distribution[dist] for dist in smaller_distances]
    plot_dist_hist(name=f"{name}_smaller_distances", output_folder=output_folder, distances=smaller_distances, counts=smaller_counts, output_format=output_format, titles=titles) #, random_distribution_short)

def plot_dist_hist(name, output_folder, distances, counts, output_format: str, random_distribution: Optional[Counter] = None, titles: bool = True, ax: Optional[plt.Axes] = None):
    own_figure = ax is None
    if own_figure:
        plt.clf()
        fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(distances, counts, width=1.0, edgecolor='black')
    if random_distribution:
        max_count = max(counts)
        random_x = sorted(random_distribution.keys())
        random_y = [random_distribution[dist] for dist in random_x]
        max_rand = max(random_y)
        random_y = [y * (max_count / max_rand) for y in random_y]
        ax.plot(random_x, random_y, color='green', label='Random Mutation Distribution')
        ax.legend()
    ax.set_xlabel('Mutation Distance')
    ax.set_ylabel('Frequency')
    if titles:
        ax.set_title(f'Mutation Distances Distribution for {name}')
    ax.set_xlim(0, max(distances) + 1)
    if own_figure:
        plt.savefig(os.path.join(output_folder, f"mutation_distances_{name}.{output_format}"), dpi=300, bbox_inches='tight')
    



def calculate_net_nucleotide_change(mutation_data_path: str) -> Dict[str, int]:
    """Calculate the total net change introduced for each nucleotide.

    For each gene, the mutations of the final generation's max-fitness
    sequence are used. Every mutation removes its reference base and
    introduces its mutant base, so the net change for a nucleotide is the
    number of times it was introduced minus the number of times it was
    removed, summed over all genes.

    Args:
        mutation_data_path (str): Path to the mutation data JSON file.

    Returns:
        Dict[str, int]: Net change count for each of "A", "C", "G", "T".
    """
    with open(mutation_data_path, 'r') as f:
        mutation_data = json.load(f)
    net_change = {"A": 0, "C": 0, "G": 0, "T": 0}
    for gene, data in tqdm(mutation_data.items(), desc="Processing genes"):
        generation_mutations = MutationsGene.from_dict(data)
        generations = sorted([int(gen) for gen in generation_mutations.generation_dict.keys()])
        final_generation = generations[-1]
        min_fit, max_fit = generation_mutations.get_init_and_optimal_fitness_generation(final_generation)
        max_seq = generation_mutations.get_equal_or_next_closest_fitness(final_generation, max_fit)
        for position, ref_base, mut_base in max_seq.mutations:
            net_change[mut_base] += 1
            net_change[ref_base] -= 1
    return net_change


def plot_net_nucleotide_change(net_change: Dict[str, int], name: str, output_format: str, output_folder: str = ".", titles: bool = True, ax: Optional[plt.Axes] = None) -> None:
    """Plot the total net nucleotide change as a simple bar plot.

    Args:
        net_change (Dict[str, int]): Net change count for each of "A", "C", "G", "T".
        name (str): Name to distinguish the output file.
        output_format (str): File format for the saved figure (e.g. "png", "pdf").
        output_folder (str): Path to the output folder for saving results. Defaults to ".".
        titles (bool): Whether to draw the plot title.
        ax (Optional[plt.Axes]): Axes to draw onto. When None, a standalone
            figure is created and saved to ``output_folder``; when given, the
            plot is drawn onto ``ax`` and nothing is saved.
    """
    nucleotides = ["A", "C", "G", "T"]
    counts = [net_change[nucleotide] for nucleotide in nucleotides]
    bar_colors = [COLORS[nucleotide] for nucleotide in nucleotides]

    own_figure = ax is None
    if own_figure:
        plt.clf()
        fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(nucleotides, counts, color=bar_colors)
    ax.set_xlabel('Nucleotide')
    ax.set_ylabel('Net Change in Count')
    if titles:
        ax.set_title(f'Net Nucleotide Change for {name}')
    if own_figure:
        plt.savefig(os.path.join(output_folder, f"net_nucleotide_change_{name}.{output_format}"), dpi=300, bbox_inches='tight')


def parse_args():
    parser = argparse.ArgumentParser(description='Analyze mutations from evolution results and generate visualizations')
    parser.add_argument('--mutation_data', '-m', help='Path to the mutation data JSON file', required=True)
    parser.add_argument('--name', '-n', help='Name to distinguish output files', required=True)
    parser.add_argument('--output_folder', '-o', help='Path to the output folder for saving results', default='.', required=False)
    parser.add_argument('--window_size', '-w', type=int, default=31, help='Window size for rolling mean plots (default: 31)')
    parser.add_argument('--generation', '-g', type=int, default=1999, help='Generation to analyze (default: 1999). Currently relevant for conservation statistics of mutations only.')
    parser.add_argument("--mutable_positions", "-mp", type=int, default=3000, help='Number of positions in which mutations can occur (default: 3000). Currently relevant for conservation statistics of mutations only.')
    parser.add_argument("--output_format", "-f", type=str, default="png", help="Output format for plots (e.g., pdf, png). Default is png.")

    # Analysis control flags - explicit inclusion
    parser.add_argument('--plot_half_max_stacked', action='store_true', help='Generate stacked histogram of mutations at half max fitness')
    parser.add_argument('--plot_mutations_location', action='store_true', help='Generate mutation location plots (both stacked and rolling by default)')
    parser.add_argument('--plot_stacked_only', action='store_true', help='Generate only stacked bar plots for mutation locations')
    parser.add_argument('--plot_rolling_only', action='store_true', help='Generate only rolling window plots for mutation locations')
    parser.add_argument("--plot_mutation_conservation", action='store_true', help='Calculate conservation statistics for mutations in each gene')
    parser.add_argument("--plot_mutation_distances", action='store_true', help='Calculate mutation distances for mutations in each gene')
    parser.add_argument("--plot_net_nucleotide_change", action='store_true', help='Plot total net change introduced per nucleotide (A, C, G, T)')
    parser.add_argument('--all', action='store_true', help='Run all analysis steps')
    parser.add_argument('--no_titles', action='store_false', dest='titles', help='Omit titles from all generated figures')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.mutation_data):
        raise FileNotFoundError(f"Mutation data file not found: {args.mutation_data}")

    args.output_format = args.output_format.lower().strip('.').strip()
    if args.output_format not in ['png', 'pdf', 'jpg', 'jpeg', 'svg', "tiff"]:
        raise ValueError(f"Unsupported output format: {args.output_format}. Supported formats are png, pdf, jpg, jpeg, svg.")
    return args


def main():
    print_section_header("ANALYZE MUTATIONS", "=")
    print_status(f"Started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    args = parse_args()
    
    print_subsection("Configuration")
    print(f"  Mutation data: {args.mutation_data}")
    print(f"  Name: {args.name}")
    print(f"  Output folder: {args.output_folder}")
    print(f"  Window size: {args.window_size}")
    print(f"  Generation: {args.generation}")
    
    # Determine which functions to run based on explicit flags
    run_half_max_stacked = args.plot_half_max_stacked or args.all
    run_mutations_location = args.plot_mutations_location or args.plot_stacked_only or args.plot_rolling_only or args.all
    run_mutation_conservation = args.plot_mutation_conservation or args.all
    run_mutation_distances = args.plot_mutation_distances or args.all
    run_net_nucleotide_change = args.plot_net_nucleotide_change or args.all

    if not (run_half_max_stacked or run_mutations_location or run_mutation_conservation or run_mutation_distances or run_net_nucleotide_change):
        raise ValueError("Currently no analysis is selected for execution, so nothing is done. Use --all to run all available analyses or use -h to get an overview of available analyses.")
    
    # Create output folder if it doesn't exist
    os.makedirs(args.output_folder, exist_ok=True)

    if run_half_max_stacked:
        try:
            print_subsection("Plotting Half Max Mutations Stacked")
            plot_hist_half_max_mutations_stacked(mutation_data_path=args.mutation_data, name=args.name, output_format=args.output_format, output_folder=args.output_folder, titles=args.titles)
            print_status("Half max mutations stacked plot completed", "SUCCESS")
        except Exception as e:
            print_status("Failed to plot half max mutations stacked", "ERROR")
            print(f"  Error details: {e}")
    
    if run_mutation_distances:
        try:
            print_subsection("Plotting Mutation Distances")
            plot_mutation_distances(mutation_data_path=args.mutation_data, name=args.name, output_format=args.output_format, output_folder=args.output_folder, titles=args.titles)
            print_status("Mutation distances plot completed", "SUCCESS")
        except Exception as e:
            print_status("Failed to calculate mutation distances", "ERROR")
            print(f"  Error details: {e}")
    
    if run_mutations_location:
        # Determine plot types based on specific flags
        if args.plot_stacked_only:
            plot_stacked, plot_rolling = True, False
        elif args.plot_rolling_only:
            plot_stacked, plot_rolling = False, True
        else:
            # Default: both plots for --plot_mutations_location or --all
            plot_stacked, plot_rolling = True, True

        try:
            print_subsection("Plotting Mutations Location")
            plot_mutations_location(mutation_data_path=args.mutation_data, name=args.name, 
                                  window_size=args.window_size,
                                  plot_stacked=plot_stacked,
                                  plot_rolling=plot_rolling,
                                  output_folder=args.output_folder,
                                  output_format=args.output_format,
                                  titles=args.titles)
            print_status("Mutations location plots completed", "SUCCESS")
        except Exception as e:
            print_status("Failed to plot mutations location", "ERROR")
            print(f"  Error details: {e}")
        
    if run_mutation_conservation:
        try:
            print_subsection("Plotting Mutation Conservation")
            plot_hist_mutation_conservation(mutation_data_path=args.mutation_data, name=args.name, output_format=args.output_format, generation=args.generation,
                                             mutable_positions=args.mutable_positions, output_folder=args.output_folder, titles=args.titles)
            print_status("Mutation conservation plot completed", "SUCCESS")
        except Exception as e:
            print_status("Failed to plot mutation conservation", "ERROR")
            print(f"  Error details: {e}")
    
    if run_net_nucleotide_change:
        try:
            print_subsection("Plotting Net Nucleotide Change")
            net_change = calculate_net_nucleotide_change(mutation_data_path=args.mutation_data)
            plot_net_nucleotide_change(net_change=net_change, name=args.name, output_format=args.output_format, output_folder=args.output_folder, titles=args.titles)
            print_status("Net nucleotide change plot completed", "SUCCESS")
        except Exception as e:
            print_status("Failed to plot net nucleotide change", "ERROR")
            print(f"  Error details: {e}")

    print_section_header("ANALYSIS COMPLETE", "=")
    print_status(f"Finished at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print_status("All selected analyses completed successfully", "SUCCESS")
    print()

if __name__ == "__main__":
    main()
