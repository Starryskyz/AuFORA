# Setup targets do not require cocotb to be installed yet.
ifneq ($(filter setup-env setup-yosys setup-cuda-lut,$(MAKECMDGOALS)),)
.PHONY: setup-env setup-yosys setup-cuda-lut
setup-env:
	bash scripts/setup_env.sh
setup-yosys:
	bash scripts/setup_yosys.sh
setup-cuda-lut:
	bash scripts/setup_env.sh --cuda
else
# CUDA LUT runs directly in Python; native simulators use cocotb makefiles.
ifneq ($(filter cuda-lut compare-cuda-lut,$(MAKECMDGOALS)),)
SIM := cuda-lut
endif
ifeq ($(SIM),cuda-lut)
CUDA_LUT_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
CUDA_LUT_PYTHON ?= $(CUDA_LUT_ROOT)/.venv/bin/python
BENCHMARK ?= gemm
BATCH ?= 1
JOBS ?= 1
CONCURRENT ?= 0
CUDA_LUT_ARGS ?=
COMPARE_ARGS ?=
.DEFAULT_GOAL := sim
.PHONY: sim cuda-lut compare-cuda-lut
sim:
	"$(CUDA_LUT_PYTHON)" "$(CUDA_LUT_ROOT)/scripts/run_benchmark.py" --benchmark $(BENCHMARK) --aufora "$(abspath $(CUDA_LUT_ROOT)/..)" --batch $(BATCH) --jobs $(JOBS) $(if $(filter 1,$(CONCURRENT)),--concurrent,) $(CUDA_LUT_ARGS)
cuda-lut: sim
compare-cuda-lut:
	@if [ "$(BENCHMARK)" != gemm ]; then echo "The comparison script currently supports GEMM only." >&2; exit 2; fi
	"$(CUDA_LUT_PYTHON)" "$(CUDA_LUT_ROOT)/scripts/compare_verilator.py" --aufora "$(abspath $(CUDA_LUT_ROOT)/..)" $(COMPARE_ARGS)
else
# Native cocotb and the GPU backend share .venv. Resolve local Python modules
# here so switching backends does not require extra PYTHONPATH exports.
export PYTHONPATH := $(CURDIR)/server:$(CURDIR)/workspace$(if $(PYTHONPATH),:$(PYTHONPATH))
COCOTB_RESOLVE_X ?= ZEROS
export COCOTB_RESOLVE_X

TOPLEVEL_LANG = verilog

# `make vcs` is a shortcut for `make SIM=vcs`.
SIM ?= $(if $(filter vcs,$(MAKECMDGOALS)),vcs,verilator)
SIM := $(SIM)
export SIM
.DEFAULT_GOAL := sim


WAVES ?= 0

COCOTB_HDL_TIMEUNIT = 1ns
COCOTB_HDL_TIMEPRECISION = 1ns

DUT      = test_cgra
CGRA     = AuFORAWithAXI
TOPLEVEL = $(DUT)
MODULE   = test_cgra

VERILOG_SOURCES += $(CURDIR)/circuits/$(DUT).v $(CURDIR)/circuits/$(CGRA).v
# VERILOG_SOURCES += $(DUT).v $(CGRA).v


# axi4 module parameters
export PARAM_DATA_WIDTH := 128
export PARAM_ADDR_WIDTH := 19
export PARAM_STRB_WIDTH := $(shell expr $(PARAM_DATA_WIDTH) / 8)
export PARAM_ID_WIDTH := 6

export PARAM_AWUSER_WIDTH := 1
export PARAM_WUSER_WIDTH := 1
export PARAM_BUSER_WIDTH := 1
export PARAM_ARUSER_WIDTH := 1
export PARAM_RUSER_WIDTH := 1

#axil parameters
export PARAM_AXIL_DATA_WIDTH := 32
export PARAM_AXIL_ADDR_WIDTH := 7
export PARAM_AXIL_STRB_WIDTH := $(shell expr $(PARAM_AXIL_DATA_WIDTH) / 8)

ifeq ($(SIM),icarus)

    COMPILE_ARGS += $(foreach v,$(filter PARAM_%,$(.VARIABLES)), \
        -P $(TOPLEVEL).$(subst PARAM_,,$(v))=$($(v)))



else ifeq ($(SIM),verilator)
#     ifneq ($(filter default undefined,$(origin CXX)),)
#         CXX := $(or $(wildcard $(abspath ../llvm-project/install/bin/clang++)),clang++)
#     endif
#     BUILD_ARGS ?= CXX=$(CXX) OPT_FAST=-O2 OPT_SLOW=-O2

    EXTRA_ARGS += -Wno-SELRANGE
    EXTRA_ARGS += -Wno-WIDTH
    EXTRA_ARGS += -Wno-CASEINCOMPLETE
#     EXTRA_ARGS += -Wno-fatal ###

    EXTRA_ARGS += $(foreach v,$(filter PARAM_%,$(.VARIABLES)), \
        -G$(subst PARAM_,,$(v))=$($(v)))

    VERILATOR_THREADS ?= 16
    EXTRA_ARGS += --threads $(VERILATOR_THREADS)
    EXTRA_ARGS += --build-jobs 16

    ifeq ($(WAVES),1)
        EXTRA_ARGS += --trace
        EXTRA_ARGS += --trace-fst
        EXTRA_ARGS += --trace-structs
    endif

else ifeq ($(SIM),vcs)
    # Keep VCS artefacts separate from Verilator/Icarus builds.
    SIM_BUILD ?= sim_build

    COMPILE_ARGS += $(foreach v,$(filter PARAM_%,$(.VARIABLES)), \
        -pvalue+$(TOPLEVEL).$(subst PARAM_,,$(v))=$($(v)))

    # cocotb invokes compilation from SIM_BUILD, simulation from this directory.
    COMPILE_ARGS += -l compile.log
    SIM_ARGS += -l $(SIM_BUILD)/vcs-sim.log
    SIM_ARGS += -k $(SIM_BUILD)/ucli.key

endif

include $(shell cocotb-config --makefiles)/Makefile.sim

.PHONY: vcs
vcs: sim

clean::
	@rm -rf sim_build
	@rm -f dump.fst
	@rm -f dump.vcd
	@rm -f $(TOPLEVEL).fst
	@rm -f results.xml

endif # native cocotb / CUDA LUT

endif # native setup / simulation
