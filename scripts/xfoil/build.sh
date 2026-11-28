#!/bin/bash
# Збирає XFOIL 6.99 без графіки (порожній драйвер X11) і ставить у ~/.local/bin/xfoil.
# Використання: scripts/xfoil/build.sh <тека Xfoil з розпакованого xfoil6.99.tgz>
# Потрібен gfortran: brew install gcc
set -euo pipefail
X="$(cd "$1" && pwd)"
HERE="$(cd "$(dirname "$0")" && pwd)"
FF="-O -fdefault-real-8 -std=legacy -fallow-argument-mismatch -w"

cp "$HERE/Xnull.c" "$X/plotlib/Xnull.c"
cd "$X/plotlib"
rm -f ./*.o libPlt.a
cc -O2 -c Xnull.c
for f in plt_base plt_font plt_util plt_color set_subs gw_subs ps_subs plt_old plt_3D; do
  gfortran $FF -c "$f.f"
done
ar r libPlt.a plt_base.o plt_font.o plt_util.o plt_color.o set_subs.o gw_subs.o \
  ps_subs.o plt_old.o plt_3D.o Xnull.o 2>/dev/null
ranlib libPlt.a

cd "$X/bin"
rm -f ./*.o xfoil
# ціль install у Makefile падає (BINDIR=/home/codes/bin) — сам бінарник при цьому зібраний
make -f Makefile_gfortran xfoil FC=gfortran CC=cc FFLAGS="$FF" FFLOPT="$FF" \
  PLTLIB="" PLTOBJ=../plotlib/libPlt.a CFLAGS="-O2 -DUNDERSCORE" >/dev/null 2>&1 || true
test -x xfoil || { echo "збірка не вдалася" >&2; exit 1; }
mkdir -p "$HOME/.local/bin"
cp xfoil "$HOME/.local/bin/xfoil"
echo "XFOIL встановлено: $HOME/.local/bin/xfoil"
