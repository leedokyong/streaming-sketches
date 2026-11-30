#!/bin/sh
# report.html → PDF (Google Chrome 헤드리스 인쇄)
cd "$(dirname "$0")"
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu \
  --no-pdf-header-footer --print-to-pdf="$PWD/스트리밍알고리즘_보고서.pdf" "file://$PWD/report.html"
