// SPDX-License-Identifier: Apache-2.0
// Append to the intact qualified source to make the C boundary total.
// UINT64_MAX denotes an input outside the original function's domain.

#[total]
#[unsafe(no_mangle)]
pub extern "C" fn ffi_append_count(n: u64) -> u64
    ensures valid {
        (n ≤ 63) → (result ≡ n + 1)
    }
    ensures domain {
        (n ≤ 63) ⊎ (result ≡ 18446744073709551615)
    }
{
    if n <= 63 {
        append_count(n)
    } else {
        18446744073709551615
    }
}

#[total]
#[unsafe(no_mangle)]
pub extern "C" fn ffi_append_sum(s: u64, x: u64) -> u64
    ensures valid {
        (s ≤ 32256 × x ≤ 512) → (result ≡ s + x)
    }
    ensures domain {
        (s ≤ 32256 × x ≤ 512) ⊎ (result ≡ 18446744073709551615)
    }
{
    if s <= 32256 && x <= 512 {
        append_sum(s, x)
    } else {
        18446744073709551615
    }
}

#[total]
#[unsafe(no_mangle)]
pub extern "C" fn ffi_append_square_sum(q: u64, x: u64) -> u64
    ensures valid {
        (q ≤ 16515072 × x ≤ 512) → (result ≡ q + x * x)
    }
    ensures domain {
        (q ≤ 16515072 × x ≤ 512) ⊎ (result ≡ 18446744073709551615)
    }
{
    if q <= 16515072 && x <= 512 {
        append_square_sum(q, x)
    } else {
        18446744073709551615
    }
}

#[total]
#[unsafe(no_mangle)]
pub extern "C" fn ffi_append_product_sum(p: u64, x: u64, y: u64) -> u64
    ensures valid {
        (p ≤ 16515072 × x ≤ 512 × y ≤ 512) → (result ≡ p + x * y)
    }
    ensures domain {
        (p ≤ 16515072 × x ≤ 512 × y ≤ 512) ⊎ (result ≡ 18446744073709551615)
    }
{
    if p <= 16515072 && x <= 512 && y <= 512 {
        append_product_sum(p, x, y)
    } else {
        18446744073709551615
    }
}

#[total]
#[unsafe(no_mangle)]
pub extern "C" fn ffi_merge_count(a: u64, b: u64) -> u64
    ensures valid {
        (a + b ≤ 64) → (result ≡ a + b)
    }
    ensures domain {
        (a + b ≤ 64) ⊎ (result ≡ 18446744073709551615)
    }
{
    if a <= 64 && b <= 64 && a + b <= 64 {
        merge_count(a, b)
    } else {
        18446744073709551615
    }
}

#[total]
#[unsafe(no_mangle)]
pub extern "C" fn ffi_merge_sum(a: u64, b: u64) -> u64
    ensures valid {
        (a + b ≤ 32768) → (result ≡ a + b)
    }
    ensures domain {
        (a + b ≤ 32768) ⊎ (result ≡ 18446744073709551615)
    }
{
    if a <= 32768 && b <= 32768 && a + b <= 32768 {
        merge_sum(a, b)
    } else {
        18446744073709551615
    }
}

#[total]
#[unsafe(no_mangle)]
pub extern "C" fn ffi_merge_square_sum(a: u64, b: u64) -> u64
    ensures valid {
        (a + b ≤ 16777216) → (result ≡ a + b)
    }
    ensures domain {
        (a + b ≤ 16777216) ⊎ (result ≡ 18446744073709551615)
    }
{
    if a <= 16777216 && b <= 16777216 && a + b <= 16777216 {
        merge_square_sum(a, b)
    } else {
        18446744073709551615
    }
}

#[total]
#[unsafe(no_mangle)]
pub extern "C" fn ffi_scatter_nonnegative(n: u64, s: u64, q: u64) -> u64
    ensures valid {
        (n ≤ 64 × s ≤ 32768 × q ≤ 16777216) → ((result ≡ 1 × s * s ≤ n * q)
        ⊎ (result ≡ 0 × n * q + 1 ≤ s * s))
    }
    ensures domain {
        (n ≤ 64 × s ≤ 32768 × q ≤ 16777216) ⊎ (result ≡ 18446744073709551615)
    }
{
    if n <= 64 && s <= 32768 && q <= 16777216 {
        scatter_nonnegative(n, s, q)
    } else {
        18446744073709551615
    }
}

#[total]
#[unsafe(no_mangle)]
pub extern "C" fn ffi_scatter_numerator(n: u64, s: u64, q: u64) -> u64
    ensures valid {
        (n ≤ 64 × s ≤ 32768 × q ≤ 16777216 × s * s ≤ n * q) → (result ≡ n * q - s * s)
    }
    ensures domain {
        (n ≤ 64 × s ≤ 32768 × q ≤ 16777216 × s * s ≤ n * q) ⊎ (result ≡ 18446744073709551615)
    }
{
    if n <= 64 && s <= 32768 && q <= 16777216 && s * s <= n * q {
        scatter_numerator(n, s, q)
    } else {
        18446744073709551615
    }
}

#[total]
#[unsafe(no_mangle)]
pub extern "C" fn ffi_population_denominator(n: u64) -> u64
    ensures valid {
        (1 ≤ n × n ≤ 64) → (result ≡ n * n × 1 ≤ result)
    }
    ensures domain {
        (1 ≤ n × n ≤ 64) ⊎ (result ≡ 18446744073709551615)
    }
{
    if 1 <= n && n <= 64 {
        population_denominator(n)
    } else {
        18446744073709551615
    }
}

#[total]
#[unsafe(no_mangle)]
pub extern "C" fn ffi_sample_denominator(n: u64) -> u64
    ensures valid {
        (2 ≤ n × n ≤ 64) → (result ≡ n * (n - 1) × 1 ≤ result)
    }
    ensures domain {
        (2 ≤ n × n ≤ 64) ⊎ (result ≡ 18446744073709551615)
    }
{
    if 2 <= n && n <= 64 {
        sample_denominator(n)
    } else {
        18446744073709551615
    }
}

#[total]
#[unsafe(no_mangle)]
pub extern "C" fn ffi_covariance_magnitude(n: u64, sx: u64, sy: u64, prod: u64) -> u64
    ensures valid {
        (n ≤ 64 × sx ≤ 32768 × sy ≤ 32768 × prod ≤ 16777216) → ((sx * sy ≤ n * prod × result ≡ n * prod - sx * sy)
        ⊎ (n * prod + 1 ≤ sx * sy × result ≡ sx * sy - n * prod))
    }
    ensures domain {
        (n ≤ 64 × sx ≤ 32768 × sy ≤ 32768 × prod ≤ 16777216) ⊎ (result ≡ 18446744073709551615)
    }
{
    if n <= 64 && sx <= 32768 && sy <= 32768 && prod <= 16777216 {
        covariance_magnitude(n, sx, sy, prod)
    } else {
        18446744073709551615
    }
}

#[total]
#[unsafe(no_mangle)]
pub extern "C" fn ffi_covariance_sign(n: u64, sx: u64, sy: u64, prod: u64) -> u64
    ensures valid {
        (n ≤ 64 × sx ≤ 32768 × sy ≤ 32768 × prod ≤ 16777216) → ((result ≡ 0 × n * prod ≡ sx * sy)
        ⊎ ((result ≡ 1 × sx * sy + 1 ≤ n * prod)
        ⊎ (result ≡ 2 × n * prod + 1 ≤ sx * sy)))
    }
    ensures domain {
        (n ≤ 64 × sx ≤ 32768 × sy ≤ 32768 × prod ≤ 16777216) ⊎ (result ≡ 18446744073709551615)
    }
{
    if n <= 64 && sx <= 32768 && sy <= 32768 && prod <= 16777216 {
        covariance_sign(n, sx, sy, prod)
    } else {
        18446744073709551615
    }
}

#[total]
#[unsafe(no_mangle)]
pub extern "C" fn ffi_gram_psd_gate(dx: u64, dy: u64, c: u64) -> u64
    ensures valid {
        (dx ≤ 1073741824 × dy ≤ 1073741824 × c ≤ 1073741824) → ((result ≡ 1 × c * c ≤ dx * dy)
        ⊎ (result ≡ 0 × dx * dy + 1 ≤ c * c))
    }
    ensures domain {
        (dx ≤ 1073741824 × dy ≤ 1073741824 × c ≤ 1073741824) ⊎ (result ≡ 18446744073709551615)
    }
{
    if dx <= 1073741824 && dy <= 1073741824 && c <= 1073741824 {
        gram_psd_gate(dx, dy, c)
    } else {
        18446744073709551615
    }
}
