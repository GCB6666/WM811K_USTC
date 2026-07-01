@echo off
xelatex -no-pdf -interaction=nonstopmode -halt-on-error course_design.tex
xelatex -no-pdf -interaction=nonstopmode -halt-on-error course_design.tex
xelatex -no-pdf -interaction=nonstopmode -halt-on-error course_design.tex
xdvipdfmx -o course_design.pdf course_design.xdv
