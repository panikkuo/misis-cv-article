.PHONY: article figures clean
article:
	xelatex -interaction=nonstopmode -halt-on-error article.tex
	xelatex -interaction=nonstopmode -halt-on-error article.tex
figures:
	MPLCONFIGDIR=/tmp/dit-report-mpl python3 research/src/analyze.py
clean:
	rm -f article.aux article.log article.out
