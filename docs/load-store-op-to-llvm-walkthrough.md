# Walkthrough: Triton's NVIDIA `LoadStoreOpToLLVM`

This document walks through
`third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp`.
It focuses on ordinary `tt.load` and `tt.store`, then summarizes atomics,
`cp.async`, and TMA. The central transformation is:

```text
distributed pointer/value/mask tensors
  + tensor layout
  + AxisInfo contiguity and alignment
  + cache and eviction attributes
                    |
                    v
per-thread, predicated, vectorized PTX memory instructions
```

## Pattern registration

`populateLoadStoreOpToLLVMPatterns` installs four groups of patterns:

```cpp
patterns.add<LoadOpConversion, StoreOpConversion>(...);

patterns.add<AtomicCASOpConversion, AtomicRMWOpConversion>(...);

patterns.add<AsyncCopyGlobalToLocalOpConversion,
             AsyncCommitGroupOpConversion,
             AsyncWaitOpConversion,
             AsyncCopyMbarrierArriveOpConversion>(...);

patterns.add<AsyncTMACopyGlobalToLocalOpConversion,
             AsyncTMACopyLocalToGlobalOpConversion,
             AsyncTMAReduceOpConversion,
             AsyncTMAGatherOpConversion,
             AsyncTMAScatterOpConversion,
             TMAStoreWaitOpConversion>(...);
```

The first group implements normal global-memory traffic. The others add atomic
memory semantics, asynchronous global-to-shared copies, and Hopper/Blackwell
TMA transfers.

## Shared vectorization logic

`LoadOpConversion` and `StoreOpConversion` inherit from
`LoadStoreConversionBase`. Its important operation is `getVectorSize`:

```cpp
unsigned getVectorSize(Value ptr) const {
  auto tensorTy = dyn_cast<RankedTensorType>(ptr.getType());
  if (!tensorTy)
    return 1;

  unsigned contiguity = axisAnalysisPass.getContiguity(ptr);
  unsigned pointeeBitWidth = triton::getPointeeBitWidth(tensorTy);
  unsigned maxVecBits = 128;
  if (targetInfo.getComputeCapability() >= 100 &&
      targetInfo.getPtxVersion() >= 88)
    maxVecBits = 256;

  return std::min(maxVecBits / pointeeBitWidth, contiguity);
}
```

AxisInfo proves how many pointer elements are consecutive. The vector size is
the smaller of that contiguity and the hardware transaction limit. With the
usual 128-bit limit:

| Element type | Bits | Maximum elements per instruction |
|---|---:|---:|
| `f64` | 64 | 2 |
| `f32` | 32 | 4 |
| `f16` | 16 | 8 |
| `i8` | 8 | 16 |

A mask can reduce this width:

```cpp
vec = std::min(vec, getMaskAlignment(mask));
```

One vector PTX instruction uses one predicate for the whole vector. Mask
alignment is the proof that a group can safely share that predicate. If the
pointer is four-way contiguous but the mask alignment is one, Triton emits four
scalar accesses.

## `LoadOpConversion`

The source operation has the form:

```mlir
%result = tt.load %ptr, %mask, %other
```

The mask and fallback value are optional. At the start of the rewrite, the code
retains both the original and converted values:

```cpp
Value ptr = op.getPtr();
Value mask = op.getMask();
Value other = op.getOther();

Value llPtr = adaptor.getPtr();
Value llMask = adaptor.getMask();
Value llOther = adaptor.getOther();
```

The original values retain tensor types, layouts, and analysis results. The
adaptor values are the already converted LLVM representations used to generate
code.

### 1. Determine per-thread ownership and vector width

```cpp
Type valueElemTy = typeConverter->convertType(
    getElementTypeOrSelf(op.getType()));
unsigned vec = getVectorSize(ptr);
unsigned numElems = getUniqueElemsPerThread(ptr.getType());
if (llMask)
  vec = std::min<size_t>(vec, getMaskAlignment(mask));
```

`numElems` is not the number of elements in the logical tensor. It is the
number of unique elements owned by the current thread under the tensor layout.

For a `tensor<128xf32, #blocked>` distributed over 128 threads, it is normally
one. A different blocked layout might give every thread four elements.

### 2. Unpack the LLVM tensor structs

The type converter represents a distributed tensor as an LLVM struct of
per-thread values. The load conversion extracts those values:

```cpp
auto ptrElems = unpackUniqueTensorElements(loc, llPtr, rewriter);
auto maskElems = unpackUniqueTensorElements(loc, llMask, rewriter);
auto otherElems = unpackUniqueTensorElements(loc, llOther, rewriter);
```

For four thread-local pointers, this is conceptually:

```mlir
%p0 = llvm.extractvalue %ptrs[0]
%p1 = llvm.extractvalue %ptrs[1]
%p2 = llvm.extractvalue %ptrs[2]
%p3 = llvm.extractvalue %ptrs[3]
```

If AxisInfo proves they point to consecutive elements and `vec == 4`, the PTX
instruction only needs `%p0`; the other pointers establish the tensor's logical
values but are implicit in the vector transaction.

### 3. Implement masked-load fallback values

Triton load semantics are:

```text
result[i] = mask[i] ? *ptr[i] : other[i]
```

A predicated PTX load leaves its destination unchanged when its predicate is
false. Triton therefore initializes destination registers from `other`, then
issues the predicated load:

```ptx
mov destination, other;
@predicate ld.global destination, [address];
```

If the predicate is false, the initialized fallback survives. Integer splat
constants are recognized specially so the replicated bit pattern can be used
as an immediate PTX operand.

### 4. Split values into vector groups

```cpp
for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
  ...
}
```

For eight elements per thread and `vec == 4`, the loop emits two vector loads:

```text
group 0: elements 0..3, address ptrElems[0]
group 1: elements 4..7, address ptrElems[4]
```

### 5. Map logical elements to PTX register words

The code computes:

```cpp
valueElemNBits = max(8, element bit width);
maxWordWidth = max(32, valueElemNBits);
totalWidth = valueElemNBits * vec;
width = min(totalWidth, maxWordWidth);
nWords = max(1, totalWidth / width);
wordNElems = width / valueElemNBits;
```

For four `f32` values:

```text
totalWidth = 128, width = 32, nWords = 4, wordNElems = 1
ld.global.v4.b32 {r0, r1, r2, r3}, [address]
```

For eight `f16` values:

```text
totalWidth = 128, width = 32, nWords = 4, wordNElems = 2
ld.global.v4.b32 {r0, r1, r2, r3}, [address]
```

Each 32-bit register contains two `f16` bit patterns. Triton later bitcasts the
register to `vector<2xf16>` and extracts its elements.

For two `f64` values:

```text
totalWidth = 128, width = 64, nWords = 2, wordNElems = 1
ld.global.v2.b64 {rd0, rd1}, [address]
```

### 6. Create PTX operands and address

Inline-assembly constraints select the PTX register class:

| Word width | Input constraint | Output constraint |
|---:|---|---|
| 64 | `l` | `=l` |
| 32 | `r` | `=r` |
| 16 | `c` | `=c` |

The address is created from the first pointer of the vector group:

```cpp
auto *addrOpr =
    ptxBuilder.newAddrOperand(ptrElems[vecStart], "l", 0);
```

The address constraint is `l` because global pointers are represented in a
64-bit PTX register.

### 7. Build the PTX opcode

```cpp
auto &ld = ptxBuilder.create("ld")
    ->o("volatile", op.getIsVolatile())
    .global()
    .o("ca", op.getCache() == triton::CacheModifier::CA)
    .o("cg", op.getCache() == triton::CacheModifier::CG)
    .o("cs", op.getCache() == triton::CacheModifier::CS)
    .o("cv", op.getCache() == triton::CacheModifier::CV)
    .o("L1::evict_first", ...)
    .o("L1::evict_last", ...)
    .o("L2::cache_hint", l2PolicyReg != Value())
    .v(nWords)
    .b(width);
```

Representative opcodes are:

```ptx
ld.global.b32
ld.global.ca.v4.b32
ld.global.v2.b64
```

Triton attributes have now become concrete PTX modifiers. The layout and
AxisInfo results have become the vector width.

The instruction is predicated with the first mask value of the vector group:

```cpp
Value pred = mask ? maskElems[vecStart] : Value{};
ld(dstsOpr, addrOpr).maybePredicate(pred, "b");
```

Mask alignment is what made using only that predicate safe.

### 8. Represent the PTX result in LLVM dialect

One PTX output word returns an integer value. Multiple words return an LLVM
struct:

```cpp
Type retTy = nWords > 1
    ? LLVM::LLVMStructType::getLiteral(ctx, retTys)
    : retTys[0];
Value ret = ptxBuilder.launch(rewriter, loc, retTy);
```

For `ld.global.v4.b32`, the inline assembly result is conceptually:

```mlir
!llvm.struct<(i32, i32, i32, i32)>
```

Triton uses inline PTX rather than `LLVM::LoadOp` to preserve predication,
cache operators, eviction hints, and exact instruction shape.

### 9. Unpack words and rebuild the result tensor

Each returned word is extracted, bitcast to a vector of logical elements, and
then scalarized:

```cpp
curr = b.extract_val(..., ret, wordIndex);
curr = b.bitcast(curr,
    LLVM::getVectorType(valueElemTy, wordNElems));
loaded = b.extract_element(valueElemTy, curr, elementIndex);
```

Finally:

```cpp
Value resultStruct = packUniqueTensorElements(
    loc, typeConverter, loadedVals, rewriter, op.getType());
rewriter.replaceOp(op, resultStruct);
```

The result is again the LLVM struct representation of this thread's fragment.

## `StoreOpConversion`

Store lowering performs the reverse transformation:

```text
LLVM struct of thread-local values
        |
        v
extract and pack PTX register words
        |
        v
combine ownership predicate and user mask
        |
        v
predicated st.global
```

It computes vector width and unpacks operands just like load lowering:

```cpp
unsigned vec = getVectorSize(ptr);
unsigned elemsPerThread = getUniqueElemsPerThread(ptr.getType());
auto ptrElems = unpackUniqueTensorElements(loc, llPtr, rewriter);
auto valueElems = unpackUniqueTensorElements(loc, llValue, rewriter);
```

### Redundant-thread predicate

Store lowering has an additional correctness predicate:

```cpp
auto freeVarMasks = getFreeVariableMasks(ptr.getType());
Value threadPred = ttg::emitRedundantThreadPredicate(
    freeVarMasks, rewriter, loc, targetInfo);
```

A layout may replicate one logical value across lanes, warps, or CTAs. Multiple
loads from the same address are normally harmless, but duplicate stores may
race or repeat side effects. This predicate chooses a canonical writer.

The final store predicate combines layout ownership and the user mask:

```cpp
Value pred = threadPred;
if (llMask)
  pred = ttg::maybeAnd(rewriter, loc, pred, maskElems[vecStart]);
```

### Pack values and emit the store

Logical values are inserted into an LLVM vector and bitcast to the integer word
required by PTX:

```cpp
Value llWord = b.undef(wordTy);
llWord = b.insert_element(wordTy, llWord, elem, elemIdx);
llWord = b.bitcast(llWord, IntegerType::get(ctx, width));
```

For two `f16` values this is a bit-preserving conversion:

```text
vector<2xf16> -> i32
```

The store opcode is built from the source attributes:

```cpp
auto &st = ptxBuilder.create("st")
    ->global()
    .o("wb", op.getCache() == triton::CacheModifier::WB)
    .o("cg", op.getCache() == triton::CacheModifier::CG)
    .o("cs", op.getCache() == triton::CacheModifier::CS)
    .o("wt", op.getCache() == triton::CacheModifier::WT)
    .o("L1::evict_first", ...)
    .o("L1::evict_last", ...)
    .o("L2::cache_hint", l2PolicyReg != Value())
    .v(nWords)
    .b(width);
```

Examples:

```ptx
@p st.global.b32 [address], r0;
@p st.global.v4.b32 [address], {r0, r1, r2, r3};
```

The inline assembly has no result, so the original `tt.store` is erased.

## Applying this to `add_kernel`

The relevant TTGIR is:

```mlir
%xv = tt.load %x_ptrs, %mask
%yv = tt.load %y_ptrs, %mask
%sum = arith.addf %xv, %yv
tt.store %out_ptrs, %sum, %mask
```

For a 128-element block distributed over four 32-thread warps, each thread
normally owns one `f32`, so `numElems == vec == 1`. The result is approximately:

```ptx
setp.lt.s32 p, offset, 128;
@p ld.global.b32 x, [x_ptr];
@p ld.global.b32 y, [y_ptr];
add.f32 sum, x, y;
@p st.global.b32 [out_ptr], sum;
```

The LLVM dialect briefly represents each tensor as `!llvm.struct<(f32)>`.
Elementwise lowering extracts the value, emits `llvm.fadd`, and repacks it;
store lowering extracts it again. Later canonicalization removes most of these
temporary aggregate operations.

If every thread instead owns four consecutive `f32` values and the mask is
four-way aligned, each source load becomes:

```ptx
@p ld.global.v4.b32 {r0, r1, r2, r3}, [address];
```

This vectorization is selected while Triton's high-level layout and AxisInfo
facts are still available. LLVM is not expected to rediscover them later.

## Cache policy

`createCachePolicy` handles `evict_first` and `evict_last`. On supported
hardware it emits a `createpolicy.fractional.L2` instruction and passes the
resulting 64-bit policy operand to memory instructions using `.L2::cache_hint`.
It is created outside the vector loop because the policy is loop-invariant.

## Atomics

`AtomicCASOpConversion`:

1. Inserts ordering barriers where required.
2. Unpacks pointer, comparison, and replacement values.
3. Computes a redundant-thread predicate.
4. Emits PTX compare-and-swap with the requested scope and semantics.
5. Reconstructs or broadcasts the old value.

`AtomicRMWOpConversion` handles add, min/max, exchange, and bitwise operations.
It also selects packed/vector atomics where supported. A zero-valued atomic add
with compatible acquire semantics can sometimes become an acquire load because
the update does not change memory.

Memory semantics and synchronization scope remain distinct decisions:

```text
semantics: relaxed, acquire, release, acquire-release
scope:     CTA, GPU, system
```

## Asynchronous copies

`AsyncCopyGlobalToLocalOpConversion` lowers global-to-shared transfers to
`cp.async` where supported. Associated operations become:

```text
AsyncCommitGroupOp -> cp.async.commit_group
AsyncWaitOp        -> cp.async.wait_group
```

The high-level async token becomes a dummy `i32`; hardware ordering is carried
by explicit commit and wait instructions, not by the token's runtime value.

## TMA

TMA conversions lower multidimensional asynchronous transfers described by a
hardware tensor descriptor. Compared with an ordinary load, they:

- move a multidimensional tile rather than per-thread scalar addresses;
- are normally issued by selected threads;
- transfer between global and shared memory asynchronously;
- coordinate completion using mbarriers;
- may multicast across CTA clusters;
- can support reduction, gather, and scatter variants.

Read these after ordinary loads/stores, shared-memory descriptors, barriers,
and cluster IDs.

## The main lowering pipeline

```text
original pointer tensor and layout
              |
              | ModuleAxisInfoAnalysis
              v
contiguity and mask alignment
              |
              v
safe per-thread vector width
              |
              | LLVM type conversion
              v
pointer, value, and mask scalars
              |
              v
PTX register-word packing
              |
              v
predicated ld.global / st.global
              |
              v
unpack load results and rebuild LLVM tensor struct
```

The key compiler-design lesson is that vectorization must be chosen before
high-level layout and alignment facts disappear. A distributed tensor memory
operation then becomes an instruction executed independently by each GPU
thread on that thread's owned addresses.
