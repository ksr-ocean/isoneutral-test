# Local Makefile for Realistic Eddy-Resolving Shelf-Slope Jet Twin
.SUFFIXES:
.PHONY: all compile_clean

ROMS_ROOT ?= /path/to/ucla-roms

all:
	mkdir -p Compile
	rsync -a $(ROMS_ROOT)/src/*.F $(ROMS_ROOT)/src/*.h Compile/
	rsync -a $(ROMS_ROOT)/src/*.opt Compile/
	rsync -a $(ROMS_ROOT)/src/Makedefs.inc Compile/
	rsync -a $(ROMS_ROOT)/src/Make.depend Compile/
	rsync -a $(ROMS_ROOT)/src/Makefile Compile/
	rm -f Compile/*.f
	cp -p *.F *.h *.opt Compile/ 2>/dev/null || :
	cd Compile && make depend 2>/dev/null || :
	cd Compile && make mpc && make -j8 && mv roms ..

compile_clean:
	rm -rf Compile roms

MAKEFLAGS += --no-print-directory
