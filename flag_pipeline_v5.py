#!/usr/bin/env python3

import os
import sys
import argparse
import atexit
import shutil
import numpy as np

from casatools import table, msmetadata
from casatasks import mstransform, flagdata


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def str2bool(value):

    if isinstance(value, bool):
        return value

    v = str(value).strip().lower()

    if v in ("true", "t", "yes", "y", "1"):
        return True

    if v in ("false", "f", "no", "n", "0"):
        return False

    raise argparse.ArgumentTypeError(
        f"Expected True/False, got '{value}'"
    )


def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Run RFLAG on an averaged Measurement Set and "
            "propagate newly detected flags to the original MS."
        )
    )

    parser.add_argument(
        "--ms",
        required=True,
        help="Input/original Measurement Set"
    )

    parser.add_argument(
        "--timebin",
        default=None,
        help="Time averaging interval, e.g. 120s. Omit to disable."
    )

    parser.add_argument(
        "--chanbin",
        type=int,
        default=1,
        help="Number of channels to average. Default: 1 (disabled)."
    )

    parser.add_argument(
        "--spw",
        default="0",
        help="Single SPW selection. Default: 0."
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Output propagated MS name."
    )

    parser.add_argument(
        "--timedevscale",
        type=float,
        default=5.0,
        help="RFLAG timedevscale. Default: 5.0."
    )

    parser.add_argument(
        "--freqdevscale",
        type=float,
        default=5.0,
        help="RFLAG freqdevscale. Default: 5.0."
    )

    parser.add_argument(
        "--datacolumn",
        default="DATA",
        help="Column used by RFLAG. Default: DATA."
    )

    parser.add_argument(
        "--chunksize",
        type=int,
        default=1000,
        help="Number of rows processed per chunk. Default: 1000."
    )

    parser.add_argument(
        "--keepavg",
        type=str2bool,
        default=False,
        metavar="True/False",
        help=(
            "True: keep the intermediate averaged MS and RFLAG MS "
            "(<base>_averaged.ms, <base>_averaged_rflag.ms). "
            "False: remove them when the pipeline exits. "
            "Default: False."
        )
    )

    args, unknown = parser.parse_known_args()

    if unknown:
        print("Ignoring additional CASA arguments:", unknown)

    if args.chanbin < 1:
        parser.error("--chanbin must be >= 1")

    if args.chunksize < 1:
        parser.error("--chunksize must be >= 1")

    if args.timedevscale <= 0 or args.freqdevscale <= 0:
        parser.error("RFLAG deviation scales must be positive.")

    return args


# ============================================================
# CASA TABLE HELPERS
# ============================================================

def read_column(ms, column):

    tb = table()

    try:
        tb.open(ms)
        result = tb.getcol(column)

    finally:
        tb.close()

    return result


def copy_ms(source, destination):

    if os.path.exists(destination):
        raise FileExistsError(
            f"Output already exists: {destination}"
        )

    tb = table()

    try:
        tb.open(source)

        tb.copy(
            destination,
            deep=True,
            valuecopy=True
        )

    finally:
        tb.close()

    print(f"Created MS copy: {destination}")


def read_metadata(ms, key_columns):

    tb = table()

    metadata = {}

    try:
        tb.open(ms)

        metadata["nrows"] = tb.nrows()

        for column in key_columns + [
            "TIME",
            "INTERVAL",
            "EXPOSURE"
        ]:

            metadata[column] = tb.getcol(column)

    finally:
        tb.close()

    return metadata


# ============================================================
# CHECK MS CHANNEL INFORMATION
# ============================================================

def get_channel_info(ms):

    md = msmetadata()

    try:

        md.open(ms)

        nspw = md.nspw()

        channel_counts = [
            md.nchan(spw)
            for spw in range(nspw)
        ]

    finally:

        md.close()

    return channel_counts


# ============================================================
# CREATE ROW MAPPING
# ============================================================

def create_row_mapping(
    original_meta,
    averaged_meta,
    key_columns
):

    n_original = original_meta["nrows"]

    n_averaged = averaged_meta["nrows"]

    print("\nCreating original-to-averaged row mapping...")

    # --------------------------------------------------------
    # Group rows using metadata keys
    # --------------------------------------------------------

    key_dtype = np.dtype([
        (column, np.int64)
        for column in key_columns
    ])

    all_keys = np.empty(
        n_original + n_averaged,
        dtype=key_dtype
    )

    for column in key_columns:

        all_keys[column] = np.concatenate([
            original_meta[column],
            averaged_meta[column]
        ])

    _, group_ids = np.unique(
        all_keys,
        return_inverse=True
    )

    original_groups = group_ids[:n_original]

    averaged_groups = group_ids[n_original:]

    # --------------------------------------------------------
    # Sort rows by group
    # --------------------------------------------------------

    original_order = np.argsort(
        original_groups,
        kind="stable"
    )

    averaged_order = np.argsort(
        averaged_groups,
        kind="stable"
    )

    original_sorted_groups = original_groups[original_order]

    averaged_sorted_groups = averaged_groups[averaged_order]

    original_unique, original_starts, original_counts = np.unique(
        original_sorted_groups,
        return_index=True,
        return_counts=True
    )

    averaged_unique, averaged_starts, averaged_counts = np.unique(
        averaged_sorted_groups,
        return_index=True,
        return_counts=True
    )

    original_lookup = {
        group: (start, count)
        for group, start, count in zip(
            original_unique,
            original_starts,
            original_counts
        )
    }

    averaged_lookup = {
        group: (start, count)
        for group, start, count in zip(
            averaged_unique,
            averaged_starts,
            averaged_counts
        )
    }

    # --------------------------------------------------------
    # Calculate integration intervals
    # --------------------------------------------------------

    original_start = (
        original_meta["TIME"] -
        original_meta["INTERVAL"] / 2
    )

    original_end = (
        original_meta["TIME"] +
        original_meta["INTERVAL"] / 2
    )

    averaged_start = (
        averaged_meta["TIME"] -
        averaged_meta["INTERVAL"] / 2
    )

    averaged_end = (
        averaged_meta["TIME"] +
        averaged_meta["INTERVAL"] / 2
    )

    # --------------------------------------------------------
    # Construct mapping
    # --------------------------------------------------------

    original_to_averaged = np.full(
        n_original,
        -1,
        dtype=np.int64
    )

    averaged_members = [None] * n_averaged

    members_per_averaged = np.zeros(
        n_averaged,
        dtype=np.int32
    )

    # Small tolerance (seconds) for floating-point edges
    time_tolerance = 1e-3

    n_ambiguous = 0

    for group, (a_start, a_count) in averaged_lookup.items():

        if group not in original_lookup:
            continue

        o_start, o_count = original_lookup[group]

        original_rows = original_order[
            o_start:o_start + o_count
        ]

        averaged_rows = averaged_order[
            a_start:a_start + a_count
        ]

        # ----------------------------------------------------
        # Assign each original row to exactly ONE averaged row,
        # using the original row's timestamp (TIME), which is
        # how mstransform bins integrations.
        #
        # The previous interval-overlap test failed when an
        # averaged row's TIME +/- INTERVAL/2 window (which
        # mstransform derives from the contributing samples)
        # partially overlapped a neighbouring original
        # integration, or adjacent windows touched to within
        # floating-point precision.
        # ----------------------------------------------------

        a_sort = np.argsort(
            averaged_meta["TIME"][averaged_rows],
            kind="stable"
        )

        averaged_rows = averaged_rows[a_sort]

        a_time = averaged_meta["TIME"][averaged_rows]

        a_t0 = averaged_start[averaged_rows] - time_tolerance

        a_t1 = averaged_end[averaged_rows] + time_tolerance

        o_time = original_meta["TIME"][original_rows]

        # Nearest averaged rows on either side of each TIME
        right = np.searchsorted(a_time, o_time, side="left")

        left = right - 1

        right_c = np.clip(right, 0, len(averaged_rows) - 1)

        left_c = np.clip(left, 0, len(averaged_rows) - 1)

        in_left = (
            (left >= 0) &
            (o_time >= a_t0[left_c]) &
            (o_time <= a_t1[left_c])
        )

        in_right = (
            (right < len(averaged_rows)) &
            (o_time >= a_t0[right_c]) &
            (o_time <= a_t1[right_c])
        )

        both = in_left & in_right

        n_ambiguous += int(np.count_nonzero(both))

        # If both windows contain the timestamp, pick the
        # averaged row whose TIME is closest.
        pick_left = in_left & (
            ~in_right |
            (
                np.abs(o_time - a_time[left_c]) <=
                np.abs(o_time - a_time[right_c])
            )
        )

        pick_right = in_right & ~pick_left

        target = np.full(len(original_rows), -1, dtype=np.int64)

        target[pick_left] = averaged_rows[left_c[pick_left]]

        target[pick_right] = averaged_rows[right_c[pick_right]]

        assigned = target >= 0

        original_to_averaged[original_rows[assigned]] = (
            target[assigned]
        )

        # Build member lists per averaged row
        assigned_rows = original_rows[assigned]

        assigned_targets = target[assigned]

        if len(assigned_rows) == 0:
            continue

        t_order = np.argsort(assigned_targets, kind="stable")

        assigned_rows = assigned_rows[t_order]

        assigned_targets = assigned_targets[t_order]

        uniq, starts, counts = np.unique(
            assigned_targets,
            return_index=True,
            return_counts=True
        )

        for averaged_row, st, ct in zip(uniq, starts, counts):

            members = np.sort(assigned_rows[st:st + ct])

            averaged_members[averaged_row] = members

            members_per_averaged[averaged_row] = ct

    mapped = np.count_nonzero(original_to_averaged >= 0)

    unmapped = np.count_nonzero(original_to_averaged == -1)

    print("\n========== MAPPING STATISTICS ==========")

    print("Original rows:", n_original)

    print("Averaged rows:", n_averaged)

    print("Mapped original rows:", mapped)

    print("Unmapped original rows:", unmapped)

    print(
        "Rows inside two averaged windows "
        "(resolved by nearest TIME):",
        n_ambiguous
    )

    return (
        original_to_averaged,
        averaged_members,
        members_per_averaged
    )


# ============================================================
# CHECK UNMAPPED ROWS
# ============================================================

def check_unmapped_rows(original_flags, original_to_averaged):

    unmapped_rows = np.where(
        original_to_averaged == -1
    )[0]

    if len(unmapped_rows) == 0:
        print("All original rows mapped.")
        return

    print("\nChecking unmapped original rows...")

    fully_flagged = 0

    partially_unflagged = 0

    for row in unmapped_rows:

        if np.all(original_flags[:, :, row]):

            fully_flagged += 1

        else:

            partially_unflagged += 1

    print("Unmapped rows:", len(unmapped_rows))

    print("Completely flagged:", fully_flagged)

    print("With unflagged cells:", partially_unflagged)

    if partially_unflagged > 0:

        raise RuntimeError(
            "Some unmapped original rows contain unflagged cells. "
            "Propagation aborted."
        )


# ============================================================
# RECONSTRUCT AND VALIDATE AVERAGED FLAGS
# ============================================================

def validate_flag_reconstruction(
    original_flags,
    averaged_flags,
    averaged_members,
    chanbin
):

    n_corr, n_original_chan, _ = original_flags.shape

    n_avg_corr, n_averaged_chan, _ = averaged_flags.shape

    if n_corr != n_avg_corr:
        raise RuntimeError("Correlation counts differ.")

    if n_original_chan != n_averaged_chan * chanbin:
        raise RuntimeError("Channel dimensions do not match chanbin.")

    print("\nValidating averaged FLAG reconstruction...")

    mismatch_rows = 0

    mismatch_cells = 0

    compared_rows = 0

    for averaged_row, members in enumerate(averaged_members):

        if members is None:
            continue

        selected = original_flags[:, :, members].transpose(
            2, 0, 1
        )

        expected = np.all(
            selected.reshape(
                len(members),
                n_corr,
                n_averaged_chan,
                chanbin
            ),
            axis=(0, 3)
        )

        actual = averaged_flags[:, :, averaged_row]

        if not np.array_equal(expected, actual):

            mismatch_rows += 1

            mismatch_cells += np.count_nonzero(
                expected != actual
            )

        compared_rows += 1

    print("Rows compared:", compared_rows)

    print("Mismatched rows:", mismatch_rows)

    print("Mismatched cells:", mismatch_cells)

    if mismatch_rows > 0:

        raise RuntimeError(
            "FLAG reconstruction failed. Propagation aborted."
        )

    print("FLAG reconstruction PASSED.")


# ============================================================
# WRITE FLAG PROPAGATION REPORT
# ============================================================

def write_flag_report(
    filename,
    averaged_meta,
    new_flags,
    averaged_members
):

    print("\nWriting flag report...")

    new_flag_counts = np.count_nonzero(
        new_flags,
        axis=(0, 1)
    )

    with open(filename, "w") as report:

        report.write(
            "# Averaged-row flag propagation report\n"
        )

        report.write(
            "# Averaged row, TIME, INTERVAL, "
            "newly flagged cells, contributing original rows\n"
        )

        for row, count in enumerate(new_flag_counts):

            if count == 0:
                continue

            members = averaged_members[row]

            if members is None:
                member_string = "NONE"
            else:
                member_string = ",".join(
                    map(str, members)
                )

            report.write(
                f"{row},"
                f"{averaged_meta['TIME'][row]:.9f},"
                f"{averaged_meta['INTERVAL'][row]:.6f},"
                f"{count},"
                f"{member_string}\n"
            )

    print("Flag report saved:", filename)


# ============================================================
# PROPAGATE FLAGS
# ============================================================

def propagate_flags(
    original_ms,
    output_ms,
    original_to_averaged,
    new_averaged_flags,
    chanbin,
    chunk_size
):

    print("\nCreating output Measurement Set...")

    copy_ms(
        original_ms,
        output_ms
    )

    print("\nExpanding averaged flags...")

    expanded_flags = np.repeat(
        new_averaged_flags,
        chanbin,
        axis=1
    )

    print("Expanded FLAG shape:", expanded_flags.shape)

    n_original = len(original_to_averaged)

    newly_changed_cells = 0

    output_tb = table()

    try:

        output_tb.open(
            output_ms,
            nomodify=False
        )

        # Confirm output table dimensions

        if output_tb.nrows() != n_original:

            raise RuntimeError(
                "Output MS row count does not match original MS."
            )

        for start in range(
            0,
            n_original,
            chunk_size
        ):

            end = min(
                start + chunk_size,
                n_original
            )

            nrows = end - start

            # Read current FLAG values

            current_flags = output_tb.getcol(
                "FLAG",
                startrow=start,
                nrow=nrows
            )

            # Find corresponding averaged rows

            mapped_rows = original_to_averaged[
                start:end
            ]

            valid = mapped_rows >= 0

            if np.any(valid):

                selected_flags = expanded_flags[
                    :,
                    :,
                    mapped_rows[valid]
                ]

                before = current_flags[
                    :,
                    :,
                    valid
                ].copy()

                current_flags[:, :, valid] |= selected_flags

                newly_changed_cells += np.count_nonzero(
                    current_flags[:, :, valid] & ~before
                )

            # Explicitly specify nrow in putcol

            output_tb.putcol(
                columnname="FLAG",
                value=current_flags,
                startrow=start,
                nrow=nrows
            )

            if start % (chunk_size * 5) == 0:

                print(
                    f"Processed {end}/{n_original} rows"
                )

    finally:

        output_tb.close()

    print(
        "\nNewly changed original FLAG cells:",
        newly_changed_cells
    )

    return newly_changed_cells

# ============================================================
# FINAL FLAG VERIFICATION
# ============================================================

def verify_final_flags(
    original_flags,
    original_ms,
    output_ms,
    report_file,
    chunk_size
):
    """Verify flag preservation and calculate channel- and antenna-wise statistics."""

    n_corr, n_chan, n_original_rows = original_flags.shape

    original_flagged = output_flagged = newly_flagged = removed_flags = 0
    original_by_channel = np.zeros(n_chan, dtype=np.int64)
    output_by_channel = np.zeros(n_chan, dtype=np.int64)
    new_by_channel = np.zeros(n_chan, dtype=np.int64)
    total_by_channel = np.zeros(n_chan, dtype=np.int64)

    # Antenna-wise accumulators. A baseline's flag cells are attributed
    # to both antennas, while autocorrelations are counted only once.
    ant_tb = table()
    ant_tb.open(original_ms + "/ANTENNA")
    antenna_names = ant_tb.getcol("NAME")
    ant_tb.close()
    n_ant = len(antenna_names)

    ant_tb = table()
    ant_tb.open(original_ms)
    antenna1_all = ant_tb.getcol("ANTENNA1")
    antenna2_all = ant_tb.getcol("ANTENNA2")
    ant_tb.close()

    original_by_antenna = np.zeros(n_ant, dtype=np.int64)
    output_by_antenna = np.zeros(n_ant, dtype=np.int64)
    new_by_antenna = np.zeros(n_ant, dtype=np.int64)
    total_by_antenna = np.zeros(n_ant, dtype=np.int64)

    output_tb = table()
    try:
        output_tb.open(output_ms)

        if output_tb.nrows() != n_original_rows:
            raise RuntimeError("Original and output MS row counts differ.")

        sample = output_tb.getcol("FLAG", startrow=0, nrow=1)
        if sample.shape[:2] != (n_corr, n_chan):
            raise RuntimeError("Original and output FLAG cell shapes differ.")

        for start in range(0, n_original_rows, chunk_size):
            end = min(start + chunk_size, n_original_rows)
            nrows = end - start

            original_chunk = original_flags[:, :, start:end]
            output_chunk = output_tb.getcol(
                "FLAG", startrow=start, nrow=nrows
            )

            if original_chunk.shape != output_chunk.shape:
                raise RuntimeError(
                    f"FLAG shape mismatch in rows {start}:{end}."
                )

            added = output_chunk & ~original_chunk
            removed = original_chunk & ~output_chunk

            original_flagged += np.count_nonzero(original_chunk)
            output_flagged += np.count_nonzero(output_chunk)
            newly_flagged += np.count_nonzero(added)
            removed_flags += np.count_nonzero(removed)

            original_by_channel += np.count_nonzero(original_chunk, axis=(0, 2))
            output_by_channel += np.count_nonzero(output_chunk, axis=(0, 2))
            new_by_channel += np.count_nonzero(added, axis=(0, 2))
            total_by_channel += n_corr * nrows

            # Antenna-wise flag statistics for rows in this chunk.
            # Each baseline contributes to both participating antennas.
            # Autocorrelations contribute only once.
            row_orig_flagged = np.count_nonzero(original_chunk, axis=(0, 1))
            row_out_flagged = np.count_nonzero(output_chunk, axis=(0, 1))
            row_new_flagged = np.count_nonzero(added, axis=(0, 1))
            row_total_cells = n_corr * n_chan

            ant1_chunk = antenna1_all[start:end]
            ant2_chunk = antenna2_all[start:end]
            non_auto = ant1_chunk != ant2_chunk

            original_by_antenna += np.bincount(
                ant1_chunk, weights=row_orig_flagged, minlength=n_ant
            ).astype(np.int64)
            output_by_antenna += np.bincount(
                ant1_chunk, weights=row_out_flagged, minlength=n_ant
            ).astype(np.int64)
            new_by_antenna += np.bincount(
                ant1_chunk, weights=row_new_flagged, minlength=n_ant
            ).astype(np.int64)
            total_by_antenna += np.bincount(
                ant1_chunk, weights=np.full(nrows, row_total_cells), minlength=n_ant
            ).astype(np.int64)

            if np.any(non_auto):
                original_by_antenna += np.bincount(
                    ant2_chunk[non_auto], weights=row_orig_flagged[non_auto], minlength=n_ant
                ).astype(np.int64)
                output_by_antenna += np.bincount(
                    ant2_chunk[non_auto], weights=row_out_flagged[non_auto], minlength=n_ant
                ).astype(np.int64)
                new_by_antenna += np.bincount(
                    ant2_chunk[non_auto], weights=row_new_flagged[non_auto], minlength=n_ant
                ).astype(np.int64)
                total_by_antenna += np.bincount(
                    ant2_chunk[non_auto],
                    weights=np.full(np.count_nonzero(non_auto), row_total_cells),
                    minlength=n_ant
                ).astype(np.int64)

            if start % (chunk_size * 5) == 0:
                print(f"Verified {end}/{n_original_rows} output rows")

    finally:
        output_tb.close()

    total_cells = int(np.sum(total_by_channel))
    final_fraction = output_flagged / total_cells

    print()
    print("\n========== FINAL FLAG VERIFICATION ==========")

    print(f"Total FLAG cells: {total_cells:,} (100.000%)")

    print(
        f"Previously flagged: {original_flagged:,} "
        f"({original_flagged / total_cells * 100:.3f}%)"
    )

    print(
        f"Newly flagged: {newly_flagged:,} "
        f"({newly_flagged / total_cells * 100:.3f}%)"
    )

    print(
        f"Previously flagged but now unflagged: {removed_flags:,} "
        f"({removed_flags / total_cells * 100:.3f}%)"
    )

    print(
        f"Final flagged: {output_flagged:,} "
        f"({output_flagged / total_cells * 100:.3f}%)"
    )

    print(
        f"Final unflagged: {total_cells - output_flagged:,} "
        f"({(total_cells - output_flagged) / total_cells * 100:.3f}%)"
    )

    if removed_flags != 0:
        raise RuntimeError("Some original flags were removed.")
    if output_flagged != original_flagged + newly_flagged:
        raise RuntimeError("Final flag count is inconsistent.")

    print("FLAG PRESERVATION PASSED.")

    original_fraction = original_by_channel / total_by_channel
    output_fraction = output_by_channel / total_by_channel
    new_fraction = new_by_channel / total_by_channel

    original_fully_flagged = np.where(
        original_by_channel == total_by_channel
    )[0]
    output_fully_flagged = np.where(
        output_by_channel == total_by_channel
    )[0]
    newly_fully_flagged = np.setdiff1d(
        output_fully_flagged, original_fully_flagged
    )

    print()
    print("========== CHANNEL-WISE FLAG DIAGNOSTICS ==========")
    print("Channel | Original (%) | Output (%) | Newly flagged (%)")

    for channel in range(n_chan):
        print(
            f"{channel:7d} | "
            f"{original_fraction[channel] * 100:12.3f} | "
            f"{output_fraction[channel] * 100:10.3f} | "
            f"{new_fraction[channel] * 100:17.3f}"
        )

    print()
    print("Fully flagged channels in original MS:",
          original_fully_flagged.tolist())
    print("Fully flagged channels in output MS:",
          output_fully_flagged.tolist())
    print("Channels newly becoming fully flagged:",
          newly_fully_flagged.tolist())

    # Append channel-wise diagnostics to the existing pipeline report.
    with open(report_file, "a") as report:
        report.write("\n\n" + "=" * 72 + "\n")
        report.write("FINAL CHANNEL-WISE FLAG DIAGNOSTICS\n")
        report.write("=" * 72 + "\n")
        report.write(
            "Channel | Original (%) | Output (%) | Newly flagged (%)\n"
        )

        for channel in range(n_chan):
            report.write(
                f"{channel:7d} | "
                f"{original_fraction[channel] * 100:12.3f} | "
                f"{output_fraction[channel] * 100:10.3f} | "
                f"{new_fraction[channel] * 100:17.3f}\n"
            )

        report.write(
            "\nFully flagged channels in original MS: "
            f"{original_fully_flagged.tolist()}\n"
        )
        report.write(
            "Fully flagged channels in output MS: "
            f"{output_fully_flagged.tolist()}\n"
        )
        report.write(
            "Channels newly becoming fully flagged: "
            f"{newly_fully_flagged.tolist()}\n"
        )
        report.write(f"Total newly flagged cells: {newly_flagged}\n")
        report.write(f"Removed original flags: {removed_flags}\n")

    print("Channel-wise diagnostics appended to:", report_file)

    # ----------------------------------------------------------
    # ANTENNA-WISE FLAG DIAGNOSTICS
    # ----------------------------------------------------------
    ant_original_fraction = np.divide(
        original_by_antenna, total_by_antenna,
        out=np.zeros(n_ant, dtype=float), where=total_by_antenna > 0
    )
    ant_output_fraction = np.divide(
        output_by_antenna, total_by_antenna,
        out=np.zeros(n_ant, dtype=float), where=total_by_antenna > 0
    )
    ant_new_fraction = np.divide(
        new_by_antenna, total_by_antenna,
        out=np.zeros(n_ant, dtype=float), where=total_by_antenna > 0
    )

    print()
    print("========== ANTENNA-WISE FLAG DIAGNOSTICS ==========")
    print("Antenna ID | Name | Original (%) | Output (%) | Newly flagged (%)")

    for ant in range(n_ant):
        print(
            f"{ant:10d} | {antenna_names[ant]:12s} | "
            f"{ant_original_fraction[ant] * 100:12.3f} | "
            f"{ant_output_fraction[ant] * 100:10.3f} | "
            f"{ant_new_fraction[ant] * 100:17.3f}"
        )

    with open(report_file, "a") as report:
        report.write("\n\n" + "=" * 72 + "\n")
        report.write("FINAL ANTENNA-WISE FLAG DIAGNOSTICS\n")
        report.write("=" * 72 + "\n")
        report.write(
            "Antenna ID | Name | Original (%) | Output (%) | Newly flagged (%)\n"
        )

        for ant in range(n_ant):
            report.write(
                f"{ant:10d} | {antenna_names[ant]:12s} | "
                f"{ant_original_fraction[ant] * 100:12.3f} | "
                f"{ant_output_fraction[ant] * 100:10.3f} | "
                f"{ant_new_fraction[ant] * 100:17.3f}\n"
            )

        report.write(
            "\nEach baseline's flag cells are attributed to both participating "
            "antennas; autocorrelations are counted once. Percentages are "
            "relative to all cells in baselines associated with that antenna.\n"
        )

    print("Antenna-wise diagnostics appended to:", report_file)


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    args = parse_arguments()

    original_ms = args.ms

    if not os.path.isdir(original_ms):

        raise FileNotFoundError(
            f"Input MS does not exist: {original_ms}"
        )

    base = os.path.splitext(original_ms)[0]

    averaged_ms = base + "_averaged.ms"

    rflag_ms = base + "_averaged_rflag.ms"

    output_ms = (
        args.output
        if args.output
        else base + "_rflag_propagated.ms"
    )

    report_file = base + "_flag_propagation_report.txt"

    # --------------------------------------------------------
    # Display configuration
    # --------------------------------------------------------

    print("\n========== FLAG PROPAGATION PIPELINE ==========")

    print("Input MS:", original_ms)

    print("Time bin:", args.timebin)

    print("Channel bin:", args.chanbin)

    print("SPW:", args.spw)

    print("Output MS:", output_ms)

    print("RFLAG timedevscale:", args.timedevscale)

    print("RFLAG freqdevscale:", args.freqdevscale)

    print("Keep intermediate MSs (--keepavg):", args.keepavg)

    # --------------------------------------------------------
    # Prevent accidental overwriting
    # --------------------------------------------------------

    for path in [
        averaged_ms,
        rflag_ms,
        output_ms
    ]:

        if os.path.exists(path):

            raise FileExistsError(
                f"{path} already exists. "
                "Remove it or choose a different output name."
            )

    # --------------------------------------------------------
    # Intermediate MSs: removed on exit unless --keepavg True
    # --------------------------------------------------------

    def _cleanup():
        for path in [
            averaged_ms,
            averaged_ms + ".flagversions",
            rflag_ms,
            rflag_ms + ".flagversions"
        ]:
            if os.path.exists(path):
                shutil.rmtree(path, ignore_errors=True)

    if args.keepavg:
        print("Keeping intermediate MSs:", averaged_ms, rflag_ms)
    else:
        atexit.register(_cleanup)

    # --------------------------------------------------------
    # Step 1: Averaging
    # --------------------------------------------------------

    print("\n[1/9] Creating averaged MS...")

    mstransform(
        vis=original_ms,
        outputvis=averaged_ms,
        datacolumn=args.datacolumn,
        spw=args.spw,
        timeaverage=args.timebin is not None,
        timebin=args.timebin if args.timebin else "0s",
        timespan="",
        chanaverage=args.chanbin > 1,
        chanbin=args.chanbin,
        keepflags=True
    )

    # --------------------------------------------------------
    # Step 2: Copy averaged MS
    # --------------------------------------------------------

    print("\n[2/9] Creating RFLAG working copy...")

    copy_ms(
        averaged_ms,
        rflag_ms
    )

    # --------------------------------------------------------
    # Step 3: RFLAG
    # --------------------------------------------------------

    print("\n[3/9] Running RFLAG...")

    flagdata(
        vis=rflag_ms,
        mode="rflag",
        datacolumn=args.datacolumn,
        timedevscale=args.timedevscale,
        freqdevscale=args.freqdevscale,
        action="apply",
        flagbackup=True
    )

    # --------------------------------------------------------
    # Step 4: Identify new flags
    # --------------------------------------------------------

    print("\n[4/9] Identifying newly introduced flags...")

    flags_before = read_column(
        averaged_ms,
        "FLAG"
    )

    flags_after = read_column(
        rflag_ms,
        "FLAG"
    )

    if flags_before.shape != flags_after.shape:

        raise RuntimeError(
            "FLAG shapes differ before and after RFLAG."
        )

    new_flags = flags_after & ~flags_before

    print(
        "Newly introduced averaged flags:",
        np.count_nonzero(new_flags)
    )

    # --------------------------------------------------------
    # Step 5: Read metadata
    # --------------------------------------------------------

    print("\n[5/9] Reading MS metadata...")

    key_columns = [
        "ANTENNA1",
        "ANTENNA2",
        "SCAN_NUMBER",
        "FIELD_ID",
        "DATA_DESC_ID",
        "OBSERVATION_ID",
        "ARRAY_ID",
        "FEED1",
        "FEED2",
        "STATE_ID"
    ]

    original_meta = read_metadata(
        original_ms,
        key_columns
    )

    averaged_meta = read_metadata(
        averaged_ms,
        key_columns
    )

    original_flags = read_column(
        original_ms,
        "FLAG"
    )

    # --------------------------------------------------------
    # Step 6: Construct mapping
    # --------------------------------------------------------

    print("\n[6/9] Constructing row mapping...")

    (
        original_to_averaged,
        averaged_members,
        members_per_averaged
    ) = create_row_mapping(
        original_meta,
        averaged_meta,
        key_columns
    )

    check_unmapped_rows(
        original_flags,
        original_to_averaged
    )

    # --------------------------------------------------------
    # Step 7: Validate reconstruction
    # --------------------------------------------------------

    print("\n[7/9] Validating averaged FLAG reconstruction...")

    validate_flag_reconstruction(
        original_flags,
        flags_before,
        averaged_members,
        args.chanbin
    )

    write_flag_report(
        report_file,
        averaged_meta,
        new_flags,
        averaged_members
    )

    # --------------------------------------------------------
    # Step 8: Propagate flags
    # --------------------------------------------------------

    print("\n[8/9] Propagating flags to original MS...")

    propagate_flags(
        original_ms,
        output_ms,
        original_to_averaged,
        new_flags,
        args.chanbin,
        args.chunksize
    )

    # --------------------------------------------------------
    # Step 9: Final verification
    # --------------------------------------------------------

    print("\n[9/9] Final verification...")

    verify_final_flags(
        original_flags,
        original_ms,
        output_ms,
        report_file,
        args.chunksize
    )

    print("\n==============================================")

    print("PIPELINE COMPLETED SUCCESSFULLY")

    print("Output MS:", output_ms)

    print("Flag report:", report_file)

    print("==============================================")


if __name__ == "__main__":

    main()