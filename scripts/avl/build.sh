#!/bin/bash
# Збирає AVL 3.40 без графіки (порожній драйвер X11) і ставить у ~/.local/bin/avl.
# AVL потрібен лише як еталон у тестах (ADR-0003), не в робочій програмі.
# Використання: scripts/avl/build.sh <тека Avl з розпакованого avl3.40b.tgz>
# Потрібен gfortran: brew install gcc
set -euo pipefail
A="$(cd "$1" && pwd)"
HERE="$(cd "$(dirname "$0")" && pwd)"
FF=(-O -std=legacy -fallow-argument-mismatch -w)

B="$A/build"
rm -rf "$B" && mkdir -p "$B" && cd "$B"
cc -O2 -c "$HERE/../xfoil/Xnull.c"
for f in plt_base plt_font plt_util plt_color set_subs gw_subs ps_subs plt_old plt_3D; do
  gfortran "${FF[@]}" -I../plotlib -c "../plotlib/$f.f"
done
gfortran "${FF[@]}" -c ../eispack/eispack.f
for f in avl aoper amode amass asetup amake ainput aoutput aoutmrf aero atrim atpforc aic \
         cdcl airutil autil aoml aplotvl aplottp aplotmd limits pltops hidden plsubs userio \
         plutil arrow3d getvm spline sgutil matrix second_g77; do
  gfortran "${FF[@]}" -I../src -c "../src/$f.f"
done
gfortran -o avl ./*.o
mkdir -p "$HOME/.local/bin"
cp avl "$HOME/.local/bin/avl"
echo "AVL встановлено: $HOME/.local/bin/avl"
