#!/usr/bin/env bash

set -e

document_map=(
1:understanding_robbins2026
2:organoid_modelV5
3:fit_idleModelV5
4:train_RL_plant_modelV5_take1
5:control_moon_cartpole
6:slides_moon_cartpole
7:organoid_modelV5b
)

# Document mapping. Add, remove, or edit an INTEGER:BASENAME entry here.
# Entries are separated by whitespace; the script adds the .tex suffix.

list_mapping() {
    local entry doc_id doc_file

    printf '%s\n\n' 'Usage: ./buildTex.sh INTEGER'
    for entry in "${document_map[@]}"; do
        doc_id=${entry%%:*}
        doc_file=${entry#*:}.tex
        printf ' %3s   %s\n' "$doc_id" "$doc_file"
    done
}

if [ "$#" -eq 0 ]; then
    list_mapping
    exit 0
fi

if [ "$#" -ne 1 ]; then
    echo "ERROR: expected exactly one integer argument." >&2
    list_mapping >&2
    exit 2
fi

tex_file=
for entry in "${document_map[@]}"; do
    doc_id=${entry%%:*}
    if [ "$1" = "$doc_id" ]; then
        tex_file=${entry#*:}.tex
        break
    fi
done

if [ -z "$tex_file" ]; then
    echo "ERROR: unknown document number: $1" >&2
    list_mapping >&2
    exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"

if [ ! -f "$tex_file" ]; then
    echo "ERROR: input file not found: ${script_dir}/${tex_file}" >&2
    exit 1
fi

doc_name="${tex_file%.tex}"
out_dir=tmp
if [ "$doc_name" = control_moon_cartpole ]; then
    assets_dir="${doc_name}-assets"
    out_dir="$assets_dir/tmp"
fi
mkdir -p "$out_dir"

if ! command -v pdflatex >/dev/null 2>&1; then
    if type module >/dev/null 2>&1; then
        module load texlive
    else
        echo "ERROR: pdflatex is unavailable and the module command is not defined." >&2
        exit 1
    fi
fi

if [ "$doc_name" = control_moon_cartpole ]; then
    (
        cd "$assets_dir"
        python3 moon_pd.py
        python3 moon_spikes.py
        python3 moon_one_sided.py
        python3 moon_carrier.py --render
        python3 moon_quantized.py --render
        python3 moon_compare.py
        python3 moon_bits.py
        python3 moon_correlation.py --render
        python3 moon_exact.py
        python3 moon_smoothing.py
        python3 moon_gain_validation.py --render
    )
fi
# Flatten only the source pages used for the report's journal panels.
# This avoids importing the publisher's malformed PDF layer metadata.
if [ "$doc_name" = understanding_robbins2026 ] && command -v gs >/dev/null 2>&1; then
    paper=../papers/1-s2.0-S2211124726000628-main.pdf
    for page in 4 9; do
        image="$out_dir/robbins-page-$page.png"
        if [ ! -s "$image" ] || [ "$paper" -nt "$image" ]; then
            gs -q -dSAFER -dBATCH -dNOPAUSE -sDEVICE=png16m -r288 \
                -dTextAlphaBits=4 -dGraphicsAlphaBits=4 \
                -dFirstPage="$page" -dLastPage="$page" \
                -sOutputFile="$image" "$paper"
        fi
    done
fi
pdflatex -interaction=nonstopmode -halt-on-error \
    -output-directory="$out_dir" "$tex_file"
pdflatex -interaction=nonstopmode -halt-on-error \
    -output-directory="$out_dir" "$tex_file"

pdf_file="${doc_name}.pdf"
mv -f "${out_dir}/${pdf_file}" "$pdf_file"

echo "Built $pdf_file (auxiliary files in ${out_dir}/)"

if [ "$(uname -s)" = "Darwin" ]; then
    open "$pdf_file"
elif [ -f /etc/os-release ] && grep -qi 'ubuntu' /etc/os-release; then
    xdg-open "$pdf_file"
elif hostname | grep -qiE 'login|nid0'; then
    gv "$pdf_file"
else
    echo "Environment not matched. PDF is ready at $pdf_file"
fi
