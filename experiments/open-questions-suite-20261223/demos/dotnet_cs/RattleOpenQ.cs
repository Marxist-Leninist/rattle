using System;
using System.Runtime.InteropServices;

namespace Rattle.Interop;

public static partial class RattleOpenQ
{
    private const string LibName = "rattle_openq_core";

    [LibraryImport(LibName, EntryPoint = "rattle_oq_ct_select_u64")]
    public static partial ulong CtSelect(ulong condBit, ulong a, ulong b);

    [LibraryImport(LibName, EntryPoint = "rattle_oq_interop_slice_valid")]
    private static partial ulong InteropSliceValid(ulong ptr, ulong offset, ulong len, ulong cap, ulong align);

    public static unsafe bool IsSpanSliceValid(ReadOnlySpan<byte> span, int offset, int length)
    {
        if (offset < 0 || length < 0) return false;
        fixed (byte* p = span)
        {
            ulong norm = ((ulong)p) % 1_000_000_000_000UL;
            if (norm == 0) norm = 1;
            return InteropSliceValid(norm, (ulong)offset, (ulong)length, (ulong)span.Length, 1) == 1;
        }
    }
}
