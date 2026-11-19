#!/usr/bin/env bash
# Sources: https://nijianmo.github.io/amazon/index.html
#          https://github.com/Mr-Peach0301/Flower#data-processing
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd -- "${script_dir}/.." && pwd)"
output_dir="${project_dir}/data/raw/amazon2018"
base_url="https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2"
categories=(Video_Games)
category_selected=false
all_selected=false
dry_run=false

usage() {
    cat <<'EOF'
Download Amazon Reviews 2018 reviews and product metadata.

Usage: bash scripts/download_amazon2018.sh [options]

Options:
  --category NAME   Select Video_Games, CDs_and_Vinyl, or Movies_and_TV.
                    Repeat to select multiple categories. Default: Video_Games.
  --all             Download all three categories (six archives, about 3.5 GB).
  --output-dir DIR  Destination; default: <project>/data/raw/amazon2018.
                    Explicit relative paths are relative to your current directory.
  --dry-run         Print URLs and destinations without downloading or creating files.
  -h, --help        Show this help.

Both reviews and metadata are downloaded. Archives stay compressed.
Existing valid archives are skipped; interrupted .part downloads are resumed.
EOF
}

die() {
    printf 'Error: %s\n' "$*" >&2
    exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --category)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die '--category requires a name.'
            [[ "$all_selected" == false ]] || die 'Use --all or --category, not both.'
            case "$2" in
                Video_Games|CDs_and_Vinyl|Movies_and_TV) ;;
                *) die "Unknown category: $2. Use Video_Games, CDs_and_Vinyl, or Movies_and_TV." ;;
            esac
            if [[ "$category_selected" == false ]]; then
                categories=("$2")
                category_selected=true
            else
                categories+=("$2")
            fi
            shift 2
            ;;
        --all)
            [[ "$category_selected" == false ]] || die 'Use --all or --category, not both.'
            categories=(Video_Games CDs_and_Vinyl Movies_and_TV)
            all_selected=true
            shift
            ;;
        --output-dir)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die '--output-dir requires a path.'
            output_dir="$2"
            shift 2
            ;;
        --dry-run)
            dry_run=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *) die "Unknown argument: $1. Use --help for usage." ;;
    esac
done

if [[ "$dry_run" == false ]]; then
    for dependency in curl gzip; do
        command -v "$dependency" >/dev/null 2>&1 || die "Required command not found: ${dependency}."
    done
    mkdir -p -- "$output_dir"
fi

download_file() {
    local relative_url="$1"
    local filename="$2"
    local url="${base_url}/${relative_url}"
    local destination="${output_dir}/${filename}"
    local partial="${destination}.part"

    if [[ "$dry_run" == true ]]; then
        printf '%s\n  -> %s\n' "$url" "$destination"
        return 0
    fi

    if [[ -e "$destination" ]]; then
        if [[ -f "$destination" ]] && gzip -t -- "$destination"; then
            printf 'Already downloaded: %s\n' "$destination"
            return 0
        fi
        printf 'Error: existing destination is not a valid gzip file: %s\n' "$destination" >&2
        return 1
    fi

    if [[ -e "$partial" && ! -f "$partial" ]]; then
        printf 'Error: partial download is not a regular file: %s\n' "$partial" >&2
        return 1
    fi

    # A previous run may have finished downloading but stopped before renaming.
    if [[ -f "$partial" ]] && gzip -t -- "$partial" 2>/dev/null; then
        mv -- "$partial" "$destination"
        printf 'Recovered completed download: %s\n' "$destination"
        return 0
    fi

    printf 'Downloading %s\n' "$url"
    if ! curl --fail --location --show-error --retry 5 --connect-timeout 30 \
        --continue-at - --output "$partial" "$url"; then
        printf 'Error: download failed; any partial data remains at %s\n' "$partial" >&2
        printf 'Run the same command to resume. If the server rejects resuming, move the .part file aside and retry.\n' >&2
        return 1
    fi

    if ! gzip -t -- "$partial"; then
        printf 'Error: downloaded file failed gzip validation: %s\n' "$partial" >&2
        printf 'Move the invalid .part file aside before retrying the download.\n' >&2
        return 1
    fi

    mv -- "$partial" "$destination"
    printf 'Downloaded and verified: %s\n' "$destination"
}

for category in "${categories[@]}"; do
    download_file "categoryFiles/${category}.json.gz" "${category}.json.gz"
    download_file "metaFiles2/meta_${category}.json.gz" "meta_${category}.json.gz"
done

if [[ "$dry_run" == false ]]; then
    printf 'Done. Archives are in %s\n' "$output_dir"
fi
