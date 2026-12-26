# HEXREX — Bare-Metal C11 + Hexagon v81 LLM Inference Engine
# Target: Samsung Galaxy Z Fold8 Ultra (Snapdragon 8 Elite Gen 5, Hexagon v81)
# Zero QNN, Zero llama.cpp — Direct FastRPC (Unsigned PD) + HVX-128B + HMX + 8MB VTCM + UFS Streaming

HEXAGON_SDK_ROOT ?= /home/antigravity/toolchains/6.7.0.0
HEXAGON_TOOLS    ?= $(HEXAGON_SDK_ROOT)/tools/HEXAGON_Tools/21.0.04/Tools
HEXAGON_RTOS     ?= $(HEXAGON_SDK_ROOT)/rtos/qurt/computev81
QAIC             ?= $(HEXAGON_SDK_ROOT)/ipc/fastrpc/qaic/bin/qaic
ANDROID_NDK_HOME ?= /opt/android-sdk/ndk/28.2.13676358
ANDROID_CC       ?= $(ANDROID_NDK_HOME)/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang

HOST_CC          ?= gcc
HEX_CC           := $(HEXAGON_TOOLS)/bin/hexagon-clang
HEX_SIM          := $(HEXAGON_TOOLS)/bin/hexagon-sim
HEX_OBJDUMP      := $(HEXAGON_TOOLS)/bin/hexagon-llvm-objdump

BUILD            := build
GEN_DIR          := $(BUILD)/gen
HOST_DIR         ?= $(BUILD)/host
HEX_DIR          := $(BUILD)/hexagon
SIM_DIR          := $(BUILD)/sim
AND_DIR          := $(BUILD)/android

ifeq ($(shell uname -s),Darwin)
HOST_ARCH        ?= -mcpu=native -D_DARWIN_C_SOURCE
else
HOST_ARCH        ?= -march=native
endif
HOST_CFLAGS      ?= -std=c11 -O3 $(HOST_ARCH) -Wall -Wextra -Wno-unused-parameter -pthread -Iinclude -DHEXREX_WITH_DFLASH2=1
HOST_LDFLAGS     := -lm -lpthread -ldl

HEX_CFLAGS       := -mv81 -mhvx -mhvx-length=128B -mhmx -G0 -O3 -std=c11 -fpic \
                    -Wall -Wextra -Wno-unused-parameter \
                    -I$(GEN_DIR) -I$(HEXAGON_SDK_ROOT)/incs -I$(HEXAGON_SDK_ROOT)/incs/stddef \
                    -I$(HEXAGON_SDK_ROOT)/ipc/fastrpc/incs \
                    -I$(HEXAGON_RTOS)/include -I$(HEXAGON_RTOS)/include/qurt -I$(HEXAGON_RTOS)/include/posix \
                    -Iinclude -Idsp

AND_CFLAGS       := -std=c11 -O3 -march=armv8.7-a+dotprod+fp16 -Wall -Wextra -Wno-unused-parameter \
                    -DHEXREX_ENABLE_FASTRPC=1 -pthread \
                    -I$(GEN_DIR) -I$(HEXAGON_SDK_ROOT)/incs -I$(HEXAGON_SDK_ROOT)/incs/stddef \
                    -I$(HEXAGON_SDK_ROOT)/ipc/fastrpc/rpcmem/inc -Iinclude
AND_LDFLAGS      := -L$(HEXAGON_SDK_ROOT)/ipc/fastrpc/remote/ship/android_aarch64 \
                    -lcdsprpc -lm -ldl -llog

.PHONY: all host hexagon sim run-sim run-skel-sim audit-spills android-all test test-parallel formal pbt-build pbt format format-check lint-fast lint arm64-qemu-build verify-arm64-qemu verify-no-device fold8 clean

all: host hexagon sim android-all

# ============================================================================
# 1. FastRPC IDL generation via Qualcomm qaic
# ============================================================================
$(GEN_DIR)/hexrex_dsp.h $(GEN_DIR)/hexrex_dsp_skel.c $(GEN_DIR)/hexrex_dsp_stub.c: idl/hexrex_dsp.idl
	@mkdir -p $(GEN_DIR)
	$(QAIC) -mdll -o $(GEN_DIR) -I$(HEXAGON_SDK_ROOT)/incs -I$(HEXAGON_SDK_ROOT)/incs/stddef idl/hexrex_dsp.idl

# ============================================================================
# 2. Hexagon v81 CDSP Skeleton (libhexrex_dsp_skel.so) — deployed to Fold8 Ultra
# ============================================================================
hexagon: $(HEX_DIR)/libhexrex_dsp_skel.so

$(HEX_DIR)/libhexrex_dsp_skel.so: $(GEN_DIR)/hexrex_dsp_skel.c dsp/hexrex_skel.c dsp/hexrex_hmx_kernels.c dsp/hexrex_hmx_v81.h dsp/hexrex_w4a8_v81.h include/hexrex_w4a8.h dsp/hexrex_hvx_v81.h dsp/hexrex_dsp_pool.h include/hexrex_dsp_abi.h
	@mkdir -p $(HEX_DIR)
	$(HEX_CC) $(HEX_CFLAGS) -c $(GEN_DIR)/hexrex_dsp_skel.c -o $(HEX_DIR)/hexrex_dsp_skel.o
	$(HEX_CC) $(HEX_CFLAGS) -c dsp/hexrex_hmx_kernels.c -o $(HEX_DIR)/hexrex_hmx_kernels.o
	$(HEX_CC) $(HEX_CFLAGS) -c dsp/hexrex_skel.c -o $(HEX_DIR)/hexrex_skel.o
	$(HEX_CC) -mv81 -G0 -fpic -shared -Wl,-Bsymbolic -Wl,-soname,libhexrex_dsp_skel.so \
		-Wl,--no-threads -Wl,--build-id \
		-o $@ $(HEX_DIR)/hexrex_dsp_skel.o $(HEX_DIR)/hexrex_hmx_kernels.o $(HEX_DIR)/hexrex_skel.o -lc
	@echo "[HEXAGON v81] Built $@ ($$(wc -c < $@) bytes)"

# ============================================================================
# 3. Hexagon QuRT Simulator ELFs (executed on Qualcomm hexagon-sim)
#    - hexrex_hmx_v79_sim.elf: full HMX v3 + HVX-128B + 8 MiB VTCM (computev79)
#    - hexrex_v81_sim.elf:     Hexagon v81 12-thread + HVX-128B + 8 MiB VTCM
#      (Note: SDK 6.7.0.0 computev81/lib/libqurt.a stubs qurt_hmx_lock2 to
#       QURT_EVAL=4; real Fold8 Ultra locks HMX via weak HAP CRM symbols in
#       libhexrex_dsp_skel.so.)
# ============================================================================
HEX_ISS := $(HEXAGON_TOOLS)/lib/iss

define BUILD_QURT_SIM_ELF
	@mkdir -p $(SIM_DIR)/$(1)
	@echo "$(HEX_ISS)/qtimer.so --csr_base=0xFC900000 --irq_p=3 --freq=19200000 --cnttid=1" > $(SIM_DIR)/$(1)/q6ss.cfg
	@echo "$(HEX_ISS)/l2vic.so 32 0xFC910000" >> $(SIM_DIR)/$(1)/q6ss.cfg
	@echo "$(HEXAGON_SDK_ROOT)/rtos/qurt/compute$(1)/debugger/lnx64/qurt_model.so" > $(SIM_DIR)/$(1)/osam.cfg
	$(HEX_CC) -m$(1) -mhvx -mhvx-length=128B -mhmx -G0 -O3 -std=c11 \
		-I$(HEXAGON_SDK_ROOT)/incs -I$(HEXAGON_SDK_ROOT)/incs/stddef \
		-I$(HEXAGON_SDK_ROOT)/rtos/qurt/compute$(1)/include \
		-I$(HEXAGON_SDK_ROOT)/rtos/qurt/compute$(1)/include/qurt \
		-I$(HEXAGON_SDK_ROOT)/rtos/qurt/compute$(1)/include/posix \
		-Iinclude -Idsp -c dsp/hexrex_hmx_kernels.c -o $(SIM_DIR)/$(1)/hexrex_hmx_kernels.o
	$(HEX_CC) -m$(1) -mhvx -mhvx-length=128B -mhmx -G0 -O3 -std=c11 \
		-I$(HEXAGON_SDK_ROOT)/incs -I$(HEXAGON_SDK_ROOT)/incs/stddef \
		-I$(HEXAGON_SDK_ROOT)/rtos/qurt/compute$(1)/include \
		-I$(HEXAGON_SDK_ROOT)/rtos/qurt/compute$(1)/include/qurt \
		-I$(HEXAGON_SDK_ROOT)/rtos/qurt/compute$(1)/include/posix \
		-Iinclude -Idsp $(3) -c dsp/hexrex_sim_main.c -o $(SIM_DIR)/$(1)/hexrex_sim_main.o
	$(HEX_CC) -m$(1) -nodefaultlibs -nostdlib \
		-Wl,-L$(HEXAGON_TOOLS)/target/hexagon/lib/$(1)/G0 \
		-Wl,-L$(HEXAGON_TOOLS)/target/hexagon/lib/ \
		-Wl,--section-start -Wl,.interp=0x23000000 \
		-Wl,--dynamic-linker= -Wl,--force-dynamic -Wl,-E -Wl,-z -Wl,muldefs \
		-o $(2) -Wl,--start-group \
		$(HEXAGON_TOOLS)/target/hexagon/lib/$(1)/G0/init.o \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/compute$(1)/lib/crt1.o \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/compute$(1)/lib/debugmon.o \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/compute$(1)/lib/libqurt.a \
		$(HEXAGON_TOOLS)/target/hexagon/lib/$(1)/G0/libc.a \
		$(HEXAGON_TOOLS)/target/hexagon/lib/$(1)/G0/libqcc.a \
		$(HEXAGON_TOOLS)/target/hexagon/lib/$(1)/G0/libhexagon.a \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/compute$(1)/lib/libqurtcfs.a \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/compute$(1)/lib/libtimer_island.a \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/compute$(1)/lib/libtimer_main.a \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/compute$(1)/lib/libposix.a \
		$(SIM_DIR)/$(1)/hexrex_hmx_kernels.o $(SIM_DIR)/$(1)/hexrex_sim_main.o \
		$(HEXAGON_TOOLS)/target/hexagon/lib/$(1)/G0/fini.o \
		-Wl,--end-group
endef

QURT_SIM_SRCS := dsp/hexrex_hmx_kernels.c dsp/hexrex_sim_main.c dsp/hexrex_hmx_v81.h dsp/hexrex_w4a8_v81.h include/hexrex_w4a8.h dsp/hexrex_hvx_v81.h dsp/hexrex_dsp_pool.h include/hexrex_dsp_abi.h

sim: $(SIM_DIR)/hexrex_hmx_v79_sim.elf $(SIM_DIR)/hexrex_v81_sim.elf

$(SIM_DIR)/hexrex_hmx_v79_sim.elf: $(QURT_SIM_SRCS)
	$(call BUILD_QURT_SIM_ELF,v79,$@)

$(SIM_DIR)/hexrex_v81_sim.elf: $(QURT_SIM_SRCS)
	$(call BUILD_QURT_SIM_ELF,v81,$@)

run-sim: sim
	@echo "=== [1/2] Running Hexagon HMX v3 + HVX-128B + 8MB VTCM Simulator (-mv79na_1) ==="
	$(HEX_SIM) -mv79na_1 --simulated_returnval \
		--usefs $(SIM_DIR)/v79 --cosim_file $(SIM_DIR)/v79/q6ss.cfg \
		--l2tcm_base 0xd800 --subsystem_base 0xFC90 --rtos $(SIM_DIR)/v79/osam.cfg \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/sdksim_bin/runelf.pbn -- $(SIM_DIR)/hexrex_hmx_v79_sim.elf
	@echo "=== [2/2] Running Hexagon v81 12-Thread + HVX-128B + 8MB VTCM Simulator (-mv81na_2) ==="
	$(HEX_SIM) -mv81na_2 --simulated_returnval \
		--usefs $(SIM_DIR)/v81 --cosim_file $(SIM_DIR)/v81/q6ss.cfg \
		--l2tcm_base 0xd800 --subsystem_base 0xFC90 --rtos $(SIM_DIR)/v81/osam.cfg \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/computev81/sdksim_bin/runelf.pbn -- $(SIM_DIR)/hexrex_v81_sim.elf

# QuRT runelf does not forward program arguments. Build the Fold8
# attention test in its own directory so it cannot replace the normal ELF.
.PHONY: run-gqa-sim
GQA_QUICK ?= 0
GQA_DIR := $(SIM_DIR)/gqa-$(GQA_QUICK)
$(GQA_DIR)/hexrex_v81_sim.elf: SIM_DIR := $(GQA_DIR)
$(GQA_DIR)/hexrex_v81_sim.elf: $(QURT_SIM_SRCS) Makefile
	$(call BUILD_QURT_SIM_ELF,v81,$@,-DHEXREX_SIM_GQA=$(GQA_QUICK))

run-gqa-sim: $(GQA_DIR)/hexrex_v81_sim.elf
	$(HEX_SIM) -mv81na_2 --simulated_returnval \
		--usefs $(GQA_DIR)/v81 --cosim_file $(GQA_DIR)/v81/q6ss.cfg \
		--l2tcm_base 0xd800 --subsystem_base 0xFC90 --rtos $(GQA_DIR)/v81/osam.cfg \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/computev81/sdksim_bin/runelf.pbn -- $<

# Production FastRPC Skeleton (dsp/hexrex_skel.c) + Real LFM3-1.7B Weights on hexagon-sim!
$(HOST_DIR)/export_lfm3_dsp_vectors: tests/export_lfm3_dsp_vectors.c host/hexrex_fastrpc.c host/hexrex_hxr.c
	@mkdir -p $(HOST_DIR)
	$(HOST_CC) $(HOST_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

$(SIM_DIR)/hexrex_skel_fastrpc_sim.elf: $(GEN_DIR)/hexrex_dsp.h dsp/hexrex_skel.c dsp/hexrex_skel_sim_harness.c dsp/hexrex_hmx_kernels.c dsp/hexrex_hmx_v81.h dsp/hexrex_w4a8_v81.h include/hexrex_w4a8.h dsp/hexrex_hvx_v81.h dsp/hexrex_dsp_pool.h include/hexrex_dsp_abi.h
	@mkdir -p $(SIM_DIR)/skel
	@echo "$(HEX_ISS)/qtimer.so --csr_base=0xFC900000 --irq_p=3 --freq=19200000 --cnttid=1" > $(SIM_DIR)/skel/q6ss.cfg
	@echo "$(HEX_ISS)/l2vic.so 32 0xFC910000" >> $(SIM_DIR)/skel/q6ss.cfg
	@echo "$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/debugger/lnx64/qurt_model.so" > $(SIM_DIR)/skel/osam.cfg
	$(HEX_CC) -mv79 -mhvx -mhvx-length=128B -mhmx -G0 -O3 -std=c11 \
		-I$(GEN_DIR) -I$(HEXAGON_SDK_ROOT)/incs -I$(HEXAGON_SDK_ROOT)/incs/stddef \
		-I$(HEXAGON_SDK_ROOT)/ipc/fastrpc/incs \
		-I$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/include \
		-I$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/include/qurt \
		-I$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/include/posix \
		-Iinclude -Idsp -c dsp/hexrex_hmx_kernels.c -o $(SIM_DIR)/skel/hexrex_hmx_kernels.o
	$(HEX_CC) -mv79 -mhvx -mhvx-length=128B -mhmx -G0 -O3 -std=c11 \
		-I$(GEN_DIR) -I$(HEXAGON_SDK_ROOT)/incs -I$(HEXAGON_SDK_ROOT)/incs/stddef \
		-I$(HEXAGON_SDK_ROOT)/ipc/fastrpc/incs \
		-I$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/include \
		-I$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/include/qurt \
		-I$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/include/posix \
		-Iinclude -Idsp -c dsp/hexrex_skel.c -o $(SIM_DIR)/skel/hexrex_skel.o
	$(HEX_CC) -mv79 -mhvx -mhvx-length=128B -mhmx -G0 -O3 -std=c11 \
		-I$(GEN_DIR) -I$(HEXAGON_SDK_ROOT)/incs -I$(HEXAGON_SDK_ROOT)/incs/stddef \
		-I$(HEXAGON_SDK_ROOT)/ipc/fastrpc/incs \
		-I$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/include \
		-I$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/include/qurt \
		-I$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/include/posix \
		-Iinclude -Idsp -c dsp/hexrex_skel_sim_harness.c -o $(SIM_DIR)/skel/hexrex_skel_sim_harness.o
	$(HEX_CC) -mv79 -nodefaultlibs -nostdlib \
		-Wl,-L$(HEXAGON_TOOLS)/target/hexagon/lib/v79/G0 \
		-Wl,-L$(HEXAGON_TOOLS)/target/hexagon/lib/ \
		-Wl,--section-start -Wl,.interp=0x23000000 \
		-Wl,--dynamic-linker= -Wl,--force-dynamic -Wl,-E -Wl,-z -Wl,muldefs \
		-o $@ -Wl,--start-group \
		$(HEXAGON_TOOLS)/target/hexagon/lib/v79/G0/init.o \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/lib/crt1.o \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/lib/debugmon.o \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/lib/libqurt.a \
		$(HEXAGON_TOOLS)/target/hexagon/lib/v79/G0/libc.a \
		$(HEXAGON_TOOLS)/target/hexagon/lib/v79/G0/libqcc.a \
		$(HEXAGON_TOOLS)/target/hexagon/lib/v79/G0/libhexagon.a \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/lib/libqurtcfs.a \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/lib/libtimer_island.a \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/lib/libtimer_main.a \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/lib/libposix.a \
		$(SIM_DIR)/skel/hexrex_hmx_kernels.o $(SIM_DIR)/skel/hexrex_skel.o $(SIM_DIR)/skel/hexrex_skel_sim_harness.o \
		$(HEXAGON_TOOLS)/target/hexagon/lib/v79/G0/fini.o \
		-Wl,--end-group

LFM3_HXR ?= /home/antigravity/models/hxr/lfm3-1.7b-hx4.hxr

run-skel-sim: $(HOST_DIR)/export_lfm3_dsp_vectors $(SIM_DIR)/hexrex_skel_fastrpc_sim.elf
	./$(HOST_DIR)/export_lfm3_dsp_vectors $(LFM3_HXR) $(SIM_DIR)/skel/lfm3_dsp_vectors.bin
	@echo "=== Running Production FastRPC Skel + Real LFM3-1.7B Weights on hexagon-sim ==="
	$(HEX_SIM) -mv79na_1 --simulated_returnval \
		--usefs $(SIM_DIR)/skel --cosim_file $(SIM_DIR)/skel/q6ss.cfg \
		--l2tcm_base 0xd800 --subsystem_base 0xFC90 --rtos $(SIM_DIR)/skel/osam.cfg \
		$(HEXAGON_SDK_ROOT)/rtos/qurt/computev79/sdksim_bin/runelf.pbn -- $(SIM_DIR)/hexrex_skel_fastrpc_sim.elf

audit-spills: $(HEX_DIR)/libhexrex_dsp_skel.so
	@echo "=== Hexagon v81 libhexrex_dsp_skel.so HMX/HVX Disassembly & Symbols ==="
	@$(HEX_OBJDUMP) -d $(HEX_DIR)/libhexrex_dsp_skel.so | grep -E "activation\.|weight\.|mxmem|cvt\.|vshuff|vqf|vmpy|vadd" | head -n 30 || true
	@$(HEXAGON_TOOLS)/bin/hexagon-nm -u $(HEX_DIR)/libhexrex_dsp_skel.so | grep -E "qurt_hmx|HAP_compute|crm_|HAP_power" || true

# ============================================================================
# 4. Host x86_64 Binaries (Shared .o compilation — compile once, link fast!)
# ============================================================================
HOST_HDRS       := $(wildcard include/*.h)
HOST_OBJ_DIR    := $(HOST_DIR)/obj
HOST_CORE_SRCS   := host/hexrex_fastrpc.c host/hexrex_hxr.c
HOST_LFM3_SRCS   := $(HOST_CORE_SRCS) host/hexrex_tokenizer.c host/hexrex_lfm3.c host/hexrex_dflash2.c
HOST_QWEN4_SRCS  := $(HOST_CORE_SRCS) host/hexrex_ufs.c host/hexrex_qwen4.c
HOST_SERVER_SRCS := $(HOST_LFM3_SRCS) host/hexrex_ufs.c host/hexrex_qwen4.c

HOST_CORE_OBJS   := $(patsubst host/%.c,$(HOST_OBJ_DIR)/host_%.o,$(HOST_CORE_SRCS))
HOST_LFM3_OBJS   := $(patsubst host/%.c,$(HOST_OBJ_DIR)/host_%.o,$(HOST_LFM3_SRCS))
HOST_QWEN4_OBJS  := $(patsubst host/%.c,$(HOST_OBJ_DIR)/host_%.o,$(HOST_QWEN4_SRCS))
HOST_SERVER_OBJS := $(patsubst host/%.c,$(HOST_OBJ_DIR)/host_%.o,$(HOST_SERVER_SRCS))

$(HOST_OBJ_DIR)/host_%.o: host/%.c $(HOST_HDRS)
	@mkdir -p $(HOST_OBJ_DIR)
	$(HOST_CC) $(HOST_CFLAGS) -c $< -o $@

$(HOST_OBJ_DIR)/test_%.o: tests/%.c $(HOST_HDRS)
	@mkdir -p $(HOST_OBJ_DIR)
	$(HOST_CC) $(HOST_CFLAGS) -c $< -o $@

host: $(HOST_DIR)/hexrex-probe $(HOST_DIR)/hexrex-quant $(HOST_DIR)/hexrex-cli \
      $(HOST_DIR)/hexrex-qwen4 $(HOST_DIR)/hexrex-server \
      $(HOST_DIR)/test_hx4 $(HOST_DIR)/test_tokenizer \
      $(HOST_DIR)/test_ring $(HOST_DIR)/test_dflash2_tree

$(HOST_DIR)/hexrex-probe: $(HOST_OBJ_DIR)/host_hexrex_probe.o $(HOST_OBJ_DIR)/host_hexrex_fastrpc.o
	@mkdir -p $(HOST_DIR)
	$(HOST_CC) $(HOST_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

$(HOST_DIR)/hexrex-quant: $(HOST_OBJ_DIR)/host_hexrex_quant.o $(HOST_CORE_OBJS)
	@mkdir -p $(HOST_DIR)
	$(HOST_CC) $(HOST_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

$(HOST_DIR)/test_hx4: $(HOST_OBJ_DIR)/test_test_hx4.o $(HOST_CORE_OBJS)
	@mkdir -p $(HOST_DIR)
	$(HOST_CC) $(HOST_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

$(HOST_DIR)/test_tokenizer: $(HOST_OBJ_DIR)/test_test_tokenizer.o $(HOST_OBJ_DIR)/host_hexrex_tokenizer.o
	@mkdir -p $(HOST_DIR)
	$(HOST_CC) $(HOST_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

$(HOST_DIR)/test_ring: $(HOST_OBJ_DIR)/test_test_ring.o $(HOST_CORE_OBJS)
	@mkdir -p $(HOST_DIR)
	$(HOST_CC) $(HOST_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

$(HOST_DIR)/test_dflash2_tree: $(HOST_OBJ_DIR)/test_test_dflash2_tree.o $(HOST_LFM3_OBJS)
	@mkdir -p $(HOST_DIR)
	$(HOST_CC) $(HOST_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

$(HOST_DIR)/hexrex-cli: $(HOST_OBJ_DIR)/host_hexrex_cli.o $(HOST_LFM3_OBJS)
	@mkdir -p $(HOST_DIR)
	$(HOST_CC) $(HOST_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

$(HOST_DIR)/hexrex-qwen4: $(HOST_OBJ_DIR)/host_hexrex_qwen4_cli.o $(HOST_QWEN4_OBJS)
	@mkdir -p $(HOST_DIR)
	$(HOST_CC) $(HOST_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

$(HOST_DIR)/hexrex-server: $(HOST_OBJ_DIR)/host_hexrex_server.o $(HOST_SERVER_OBJS)
	@mkdir -p $(HOST_DIR)
	$(HOST_CC) $(HOST_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

# ============================================================================
# 5. Android ARM64 Binaries (aarch64-linux-android35 for Galaxy Z Fold8 Ultra)
# ============================================================================
android-all: hexagon $(AND_DIR)/hexrex-probe $(AND_DIR)/hexrex-quant \
             $(AND_DIR)/hexrex-cli $(AND_DIR)/hexrex-qwen4 $(AND_DIR)/hexrex-server

$(AND_DIR)/hexrex-probe $(AND_DIR)/hexrex-quant $(AND_DIR)/hexrex-cli $(AND_DIR)/hexrex-qwen4 $(AND_DIR)/hexrex-server: $(HOST_HDRS)

$(AND_DIR)/hexrex-probe: $(GEN_DIR)/hexrex_dsp_stub.c host/hexrex_probe.c host/hexrex_fastrpc.c
	@mkdir -p $(AND_DIR)
	$(ANDROID_CC) $(AND_CFLAGS) -Wno-deprecated-declarations \
		$(GEN_DIR)/hexrex_dsp_stub.c host/hexrex_probe.c host/hexrex_fastrpc.c \
		-o $@ $(AND_LDFLAGS)
	@echo "[ANDROID ARM64] Built $@ ($$(wc -c < $@) bytes)"

$(AND_DIR)/hexrex-quant: $(GEN_DIR)/hexrex_dsp_stub.c host/hexrex_quant.c $(HOST_CORE_SRCS)
	@mkdir -p $(AND_DIR)
	$(ANDROID_CC) $(AND_CFLAGS) -Wno-deprecated-declarations \
		$(GEN_DIR)/hexrex_dsp_stub.c host/hexrex_quant.c $(HOST_CORE_SRCS) \
		-o $@ $(AND_LDFLAGS)
	@echo "[ANDROID ARM64] Built $@ ($$(wc -c < $@) bytes)"

$(AND_DIR)/hexrex-cli $(AND_DIR)/hexrex-server: include/hexrex_code_pairs.h include/hexrex_dflash2.h include/hexrex_lfm3.h

$(AND_DIR)/hexrex-cli: $(GEN_DIR)/hexrex_dsp_stub.c host/hexrex_cli.c $(HOST_LFM3_SRCS)
	@mkdir -p $(AND_DIR)
	$(ANDROID_CC) $(AND_CFLAGS) -DHEXREX_WITH_DFLASH2=1 -Wno-deprecated-declarations \
		$(GEN_DIR)/hexrex_dsp_stub.c host/hexrex_cli.c $(HOST_LFM3_SRCS) \
		-o $@ $(AND_LDFLAGS)
	@echo "[ANDROID ARM64] Built $@ ($$(wc -c < $@) bytes)"

$(AND_DIR)/hexrex-qwen4: $(GEN_DIR)/hexrex_dsp_stub.c host/hexrex_qwen4_cli.c $(HOST_QWEN4_SRCS)
	@mkdir -p $(AND_DIR)
	$(ANDROID_CC) $(AND_CFLAGS) -Wno-deprecated-declarations \
		$(GEN_DIR)/hexrex_dsp_stub.c host/hexrex_qwen4_cli.c $(HOST_QWEN4_SRCS) \
		-o $@ $(AND_LDFLAGS)
	@echo "[ANDROID ARM64] Built $@ ($$(wc -c < $@) bytes)"

$(AND_DIR)/hexrex-server: $(GEN_DIR)/hexrex_dsp_stub.c host/hexrex_server.c include/hexrex_chat_ui.h include/hexrex_decode_stats.h $(HOST_SERVER_SRCS)
	@mkdir -p $(AND_DIR)
	$(ANDROID_CC) $(AND_CFLAGS) -DHEXREX_WITH_DFLASH2=1 -Wno-deprecated-declarations \
		$(GEN_DIR)/hexrex_dsp_stub.c host/hexrex_server.c $(HOST_SERVER_SRCS) \
		-o $@ $(AND_LDFLAGS) -landroid
	@echo "[ANDROID ARM64] Built $@ ($$(wc -c < $@) bytes)"

test: host
	./$(HOST_DIR)/hexrex-probe
	./$(HOST_DIR)/test_hx4
	./$(HOST_DIR)/test_tokenizer
	./$(HOST_DIR)/test_ring
	./$(HOST_DIR)/test_dflash2_tree

test-parallel: host
	@bash -euo pipefail -c ' \
		pids=(); \
		for t in hexrex-probe test_hx4 test_tokenizer test_ring test_dflash2_tree; do \
			./$(HOST_DIR)/"$$t" > "$(HOST_DIR)/$$t.out" 2>&1 & pids+=($$!); \
		done; \
		rc=0; \
		for i in "$${!pids[@]}"; do \
			wait "$${pids[$$i]}" || rc=1; \
		done; \
		for t in hexrex-probe test_hx4 test_tokenizer test_ring test_dflash2_tree; do \
			cat "$(HOST_DIR)/$$t.out"; \
		done; \
		exit $$rc'

# ============================================================================
# 6. Formal Verification (Quint + Z3 SMT) & Property-Based Testing (ASan/UBSan/TSan + Hypothesis)
# ============================================================================
PBT_DIR    := $(BUILD)/pbt
PBT_CC     ?= $(HOST_CC)
PBT_RAW_CC := $(lastword $(PBT_CC))
PBT_PYTHON ?= python3

formal:
	@bash -euo pipefail -c ' \
		mkdir -p $(BUILD)/formal; \
		quint run --verbosity=1 --main=spinpool_fixed --invariant=allSafety --max-samples=10000 --max-steps=40 formal/spinpool.qnt > $(BUILD)/formal/spinpool.out 2>&1 & p1=$$!; \
		quint run --verbosity=1 --invariant=allSafety --max-samples=10000 --max-steps=80 formal/spsc_ring.qnt > $(BUILD)/formal/spsc_ring.out 2>&1 & p2=$$!; \
		quint run --verbosity=1 --invariant=allSafety --max-samples=10000 --max-steps=80 formal/ufs_lru.qnt > $(BUILD)/formal/ufs_lru.out 2>&1 & p3=$$!; \
		quint run --verbosity=1 --invariant=allSafety --max-samples=10000 --max-steps=80 formal/multi_arena.qnt > $(BUILD)/formal/multi_arena.out 2>&1 & p4=$$!; \
		$(PBT_PYTHON) formal/verify_z3_proofs.py > $(BUILD)/formal/z3.out 2>&1 & p5=$$!; \
		rc=0; \
		wait $$p1 || rc=1; wait $$p2 || rc=1; wait $$p3 || rc=1; wait $$p4 || rc=1; wait $$p5 || rc=1; \
		cat $(BUILD)/formal/spinpool.out $(BUILD)/formal/spsc_ring.out $(BUILD)/formal/ufs_lru.out $(BUILD)/formal/multi_arena.out $(BUILD)/formal/z3.out; \
		exit $$rc'

PBT_TSAN_CFLAGS := -std=c11 -O2 $(HOST_ARCH) -g -fsanitize=thread -Wall -Wextra -Wno-unused-parameter -pthread -Iinclude
PBT_ASAN_CFLAGS := -std=c11 -O2 $(HOST_ARCH) -g -fPIC -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wno-unused-parameter -pthread -Iinclude -DHEXREX_WITH_DFLASH2=1

PBT_TSAN_OBJS := $(PBT_DIR)/tsan/test_pbt_tsan.o \
                 $(patsubst host/%.c,$(PBT_DIR)/tsan/host_%.o,host/hexrex_hxr.c host/hexrex_ufs.c host/hexrex_fastrpc.c)
PBT_ASAN_LFM3_OBJS := $(patsubst host/%.c,$(PBT_DIR)/asan/host_%.o,$(HOST_LFM3_SRCS))

$(PBT_DIR)/tsan/host_%.o: host/%.c $(HOST_HDRS)
	@mkdir -p $(PBT_DIR)/tsan
	$(PBT_CC) $(PBT_TSAN_CFLAGS) -c $< -o $@

$(PBT_DIR)/tsan/%.o: tests/pbt/%.c $(HOST_HDRS)
	@mkdir -p $(PBT_DIR)/tsan
	$(PBT_CC) $(PBT_TSAN_CFLAGS) -c $< -o $@

$(PBT_DIR)/asan/host_%.o: host/%.c $(HOST_HDRS)
	@mkdir -p $(PBT_DIR)/asan
	$(PBT_CC) $(PBT_ASAN_CFLAGS) -c $< -o $@

$(PBT_DIR)/asan/%.o: tests/pbt/%.c $(HOST_HDRS) host/hexrex_server.c
	@mkdir -p $(PBT_DIR)/asan
	$(PBT_CC) $(PBT_ASAN_CFLAGS) -c $< -o $@

$(PBT_DIR)/test_pbt_tsan: $(PBT_TSAN_OBJS)
	@mkdir -p $(PBT_DIR)
	$(PBT_CC) $(PBT_TSAN_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

$(PBT_DIR)/test_pbt_dflash2_boundary: $(PBT_DIR)/asan/test_pbt_dflash2_boundary.o $(PBT_ASAN_LFM3_OBJS)
	@mkdir -p $(PBT_DIR)
	$(PBT_CC) $(PBT_ASAN_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

$(PBT_DIR)/libhexrex_pbt.so: $(PBT_DIR)/asan/pbt_server_shim.o $(PBT_ASAN_LFM3_OBJS) $(PBT_DIR)/asan/host_hexrex_ufs.o $(PBT_DIR)/asan/host_hexrex_qwen4.o
	@mkdir -p $(PBT_DIR)
	$(PBT_CC) $(PBT_ASAN_CFLAGS) -shared $^ -o $@ $(HOST_LDFLAGS)

pbt-build: $(PBT_DIR)/test_pbt_tsan $(PBT_DIR)/test_pbt_dflash2_boundary $(PBT_DIR)/libhexrex_pbt.so

pbt: pbt-build
	@bash -euo pipefail -c ' \
		ASAN_LIB="$$($(PBT_RAW_CC) -print-file-name=libasan.so)"; \
		(if command -v setarch >/dev/null 2>&1; then setarch $$(uname -m) -R ./$(PBT_DIR)/test_pbt_tsan; else ./$(PBT_DIR)/test_pbt_tsan; fi) > $(PBT_DIR)/tsan.out 2>&1 & p1=$$!; \
		ASAN_OPTIONS=detect_leaks=1 ./$(PBT_DIR)/test_pbt_dflash2_boundary > $(PBT_DIR)/asan_boundary.out 2>&1 & p2=$$!; \
		LD_PRELOAD="$$ASAN_LIB" ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
			$(PBT_PYTHON) -u tests/pbt/test_hypothesis_pbt.py > $(PBT_DIR)/hypothesis.out 2>&1 & p3=$$!; \
		rc=0; \
		wait $$p1 || rc=1; wait $$p2 || rc=1; wait $$p3 || rc=1; \
		cat $(PBT_DIR)/tsan.out $(PBT_DIR)/asan_boundary.out $(PBT_DIR)/hypothesis.out; \
		exit $$rc'

# ============================================================================
# 7. Device-Free Full Stack Verification (QEMU ARMv8.7 NEON + FastRPC Skel Sim + ELF/ABI Audit)
# ============================================================================
ARM64_QEMU_DIR     := $(BUILD)/arm64-qemu
ARM64_QEMU_OBJ_DIR := $(ARM64_QEMU_DIR)/obj
ARM64_QEMU_CC      ?= aarch64-linux-gnu-gcc
ARM64_QEMU_CFLAGS  := -std=c11 -O3 -march=armv8.7-a+dotprod+fp16 -Wall -Wextra -Wno-unused-parameter -pthread -Iinclude -DHEXREX_WITH_DFLASH2=1

ARM64_CORE_OBJS := $(patsubst host/%.c,$(ARM64_QEMU_OBJ_DIR)/host_%.o,$(HOST_CORE_SRCS))
ARM64_LFM3_OBJS := $(patsubst host/%.c,$(ARM64_QEMU_OBJ_DIR)/host_%.o,$(HOST_LFM3_SRCS))

$(ARM64_QEMU_OBJ_DIR)/host_%.o: host/%.c $(HOST_HDRS)
	@mkdir -p $(ARM64_QEMU_OBJ_DIR)
	$(ARM64_QEMU_CC) $(ARM64_QEMU_CFLAGS) -c $< -o $@

$(ARM64_QEMU_OBJ_DIR)/test_%.o: tests/%.c $(HOST_HDRS)
	@mkdir -p $(ARM64_QEMU_OBJ_DIR)
	$(ARM64_QEMU_CC) $(ARM64_QEMU_CFLAGS) -c $< -o $@

$(ARM64_QEMU_DIR)/test_hx4: $(ARM64_QEMU_OBJ_DIR)/test_test_hx4.o $(ARM64_CORE_OBJS)
	@mkdir -p $(ARM64_QEMU_DIR)
	$(ARM64_QEMU_CC) $(ARM64_QEMU_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

$(ARM64_QEMU_DIR)/test_ring: $(ARM64_QEMU_OBJ_DIR)/test_test_ring.o $(ARM64_CORE_OBJS)
	@mkdir -p $(ARM64_QEMU_DIR)
	$(ARM64_QEMU_CC) $(ARM64_QEMU_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

$(ARM64_QEMU_DIR)/test_tokenizer: $(ARM64_QEMU_OBJ_DIR)/test_test_tokenizer.o $(ARM64_QEMU_OBJ_DIR)/host_hexrex_tokenizer.o
	@mkdir -p $(ARM64_QEMU_DIR)
	$(ARM64_QEMU_CC) $(ARM64_QEMU_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

$(ARM64_QEMU_DIR)/test_dflash2_tree: $(ARM64_QEMU_OBJ_DIR)/test_test_dflash2_tree.o $(ARM64_LFM3_OBJS)
	@mkdir -p $(ARM64_QEMU_DIR)
	$(ARM64_QEMU_CC) $(ARM64_QEMU_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

$(ARM64_QEMU_DIR)/hexrex-cli: $(ARM64_QEMU_OBJ_DIR)/host_hexrex_cli.o $(ARM64_LFM3_OBJS)
	@mkdir -p $(ARM64_QEMU_DIR)
	$(ARM64_QEMU_CC) $(ARM64_QEMU_CFLAGS) $^ -o $@ $(HOST_LDFLAGS)

arm64-qemu-build: $(ARM64_QEMU_DIR)/test_hx4 $(ARM64_QEMU_DIR)/test_ring \
                  $(ARM64_QEMU_DIR)/test_tokenizer $(ARM64_QEMU_DIR)/test_dflash2_tree \
                  $(ARM64_QEMU_DIR)/hexrex-cli

verify-arm64-qemu: arm64-qemu-build
	@bash -euo pipefail -c ' \
		pids=(); \
		for t in test_hx4 test_ring test_tokenizer test_dflash2_tree; do \
			qemu-aarch64 -L /usr/aarch64-linux-gnu ./$(ARM64_QEMU_DIR)/"$$t" > "$(ARM64_QEMU_DIR)/$$t.out" 2>&1 & pids+=($$!); \
		done; \
		rc=0; \
		for i in "$${!pids[@]}"; do \
			wait "$${pids[$$i]}" || rc=1; \
		done; \
		for t in test_hx4 test_ring test_tokenizer test_dflash2_tree; do \
			cat "$(ARM64_QEMU_DIR)/$$t.out"; \
		done; \
		exit $$rc'

format:
	bash scripts/run_lint.sh --format

format-check:
	bash scripts/run_lint.sh --format-check

lint-fast:
	bash scripts/run_lint.sh --fast

lint:
	bash scripts/run_lint.sh

verify-no-device: format-check lint all test run-sim run-skel-sim verify-arm64-qemu formal pbt
	python3 scripts/verify_no_device_audit.py

fold8:
	./fold8.sh

clean:
	rm -rf $(BUILD)
