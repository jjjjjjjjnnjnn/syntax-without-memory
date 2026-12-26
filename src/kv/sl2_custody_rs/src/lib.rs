//! Zero-dependency exact `u128` `SL_2(F_{2^61-1})` holonomy custody engine.
//!
//! Bit-for-bit parity with `src/kv/holonomy_custody_v87_sl2_spin4.py`:
//! - Exact Mersenne prime modulus `P = (1 << 61) - 1 = 2305843009213693951`.
//! - Exact `u128` modular arithmetic (`sl2_mul`, `sl2_det`, `sl2_adjugate_inv`,
//!   `sl2_unipotent_product`, `sl2_residual`, 32-byte little-endian pack/unpack).
//! - Pure-Rust FIPS 180-4 SHA-256 + RFC 2104 HMAC-SHA256 for keyed generators.
//! - Exact backward page repair (`repair_page_backward`) with fail-closed
//!   corrupted cold-tier rejection.

/// Exact 61-bit Mersenne prime modulus `2^61 - 1`.
pub const P_MERSENNE_61: u64 = (1u64 << 61) - 1;
/// Packed `SL_2(F_p)` custody header size in bytes (`4 x u64` little-endian).
pub const SL2_BYTES_PER_PAGE: usize = 32;
/// Default V87 domain-separation salt matching `holonomy_custody_v87_sl2_spin4.py`.
pub const DEFAULT_SL2_SALT: &str = "jufo_v87_keyed_sl2_fp_m61_v1";

/// Exact `2x2` matrix `[[a, b], [c, d]]` over `F_{2^61 - 1}` with `det == 1 mod P`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sl2Matrix {
    pub a: u64,
    pub b: u64,
    pub c: u64,
    pub d: u64,
}

/// Identity matrix in `SL_2(F_{2^61-1})`.
pub const SL2_EYE: Sl2Matrix = Sl2Matrix {
    a: 1,
    b: 0,
    c: 0,
    d: 1,
};

/// Result of `repair_page_backward`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RepairPageResult {
    pub expected_page_h: Sl2Matrix,
    pub prefix_at_page: Sl2Matrix,
    pub residual: u64,
    pub verified: bool,
}

/// Exact Mersenne reduction `x mod (2^61 - 1)` valid for all `x: u128`.
#[inline(always)]
pub fn mod_p_u128(x: u128) -> u64 {
    const P128: u128 = P_MERSENNE_61 as u128;
    let t1 = (x & P128) + (x >> 61);
    let t2 = (t1 & P128) + (t1 >> 61);
    let mut r = ((t2 & P128) + (t2 >> 61)) as u64;
    if r >= P_MERSENNE_61 {
        r -= P_MERSENNE_61;
    }
    r
}

/// Exact modular addition `(a + b) mod P` for `a, b < P`.
#[inline(always)]
pub fn add_mod(a: u64, b: u64) -> u64 {
    let s = a + b;
    if s >= P_MERSENNE_61 {
        s - P_MERSENNE_61
    } else {
        s
    }
}

/// Exact modular subtraction `(a - b) mod P` for `a, b < P`.
#[inline(always)]
pub fn sub_mod(a: u64, b: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        P_MERSENNE_61 - (b - a)
    }
}

/// Exact modular negation `(-a) mod P` for `a < P`.
#[inline(always)]
pub fn neg_mod(a: u64) -> u64 {
    if a == 0 {
        0
    } else {
        P_MERSENNE_61 - a
    }
}

/// Exact modular multiplication `(a * b) mod P` via `u128`.
#[inline(always)]
pub fn mul_mod(a: u64, b: u64) -> u64 {
    mod_p_u128((a as u128) * (b as u128))
}

/// Exact determinant `(a*d - b*c) mod P`.
#[inline(always)]
pub fn sl2_det(m: Sl2Matrix) -> u64 {
    let ad = mul_mod(m.a, m.d);
    let bc = mul_mod(m.b, m.c);
    sub_mod(ad, bc)
}

/// Fail-closed invariant check: all entries `< P` and `det == 1 mod P`.
#[inline(always)]
pub fn sl2_validate(m: Sl2Matrix) -> Result<Sl2Matrix, &'static str> {
    if m.a >= P_MERSENNE_61
        || m.b >= P_MERSENNE_61
        || m.c >= P_MERSENNE_61
        || m.d >= P_MERSENNE_61
    {
        return Err("sl2_entry_out_of_range");
    }
    if sl2_det(m) != 1 {
        return Err("sl2_det_not_one");
    }
    Ok(m)
}

/// Exact `u128` 2x2 matrix product `X @ Y mod P` in `SL_2(F_{2^61-1})`.
#[inline(always)]
pub fn sl2_mul(x: Sl2Matrix, y: Sl2Matrix) -> Sl2Matrix {
    let a = mod_p_u128((x.a as u128) * (y.a as u128) + (x.b as u128) * (y.c as u128));
    let b = mod_p_u128((x.a as u128) * (y.b as u128) + (x.b as u128) * (y.d as u128));
    let c = mod_p_u128((x.c as u128) * (y.a as u128) + (x.d as u128) * (y.c as u128));
    let d = mod_p_u128((x.c as u128) * (y.b as u128) + (x.d as u128) * (y.d as u128));
    Sl2Matrix { a, b, c, d }
}

/// Exact `O(1)` adjugate inverse `[[d, -b], [-c, a]] mod P` (fail-closed if invalid).
#[inline(always)]
pub fn sl2_adjugate_inv(m: Sl2Matrix) -> Result<Sl2Matrix, &'static str> {
    let v = sl2_validate(m)?;
    Ok(Sl2Matrix {
        a: v.d,
        b: neg_mod(v.b),
        c: neg_mod(v.c),
        d: v.a,
    })
}

/// Construct unipotent product `[[1, u], [0, 1]] @ [[1, 0], [v, 1]] mod P = [[1 + u*v, u], [v, 1]]`.
#[inline(always)]
pub fn sl2_unipotent_product(u: u64, v: u64) -> Sl2Matrix {
    let um = mod_p_u128(u as u128);
    let vm = mod_p_u128(v as u128);
    let uv = mul_mod(um, vm);
    Sl2Matrix {
        a: add_mod(1, uv),
        b: um,
        c: vm,
        d: 1,
    }
}

/// Exact modular `L_inf` residual in `[0, (P - 1) / 2]`; strictly `0` iff identical mod `P`.
#[inline(always)]
pub fn sl2_residual(expected: Sl2Matrix, observed: Sl2Matrix) -> u64 {
    let pairs = [
        (expected.a, observed.a),
        (expected.b, observed.b),
        (expected.c, observed.c),
        (expected.d, observed.d),
    ];
    let mut max_r: u64 = 0;
    for (xe, xo) in pairs {
        let e = if xe >= P_MERSENNE_61 {
            mod_p_u128(xe as u128)
        } else {
            xe
        };
        let o = if xo >= P_MERSENNE_61 {
            mod_p_u128(xo as u128)
        } else {
            xo
        };
        let diff = sub_mod(e, o);
        let alt = P_MERSENNE_61 - diff;
        let r = if diff <= alt { diff } else { alt };
        if r > max_r {
            max_r = r;
        }
    }
    max_r
}

/// Exact modular commutator residual between `G_a @ G_b` and `G_b @ G_a`.
#[inline(always)]
pub fn sl2_commutator_residual(g_a: Sl2Matrix, g_b: Sl2Matrix) -> u64 {
    sl2_residual(sl2_mul(g_a, g_b), sl2_mul(g_b, g_a))
}

/// Pack validated `SL_2(F_p)` state into 32 bytes (`4 x u64` little-endian).
#[inline(always)]
pub fn sl2_pack_bytes(m: Sl2Matrix) -> Result<[u8; SL2_BYTES_PER_PAGE], &'static str> {
    let v = sl2_validate(m)?;
    let mut out = [0u8; SL2_BYTES_PER_PAGE];
    out[0..8].copy_from_slice(&v.a.to_le_bytes());
    out[8..16].copy_from_slice(&v.b.to_le_bytes());
    out[16..24].copy_from_slice(&v.c.to_le_bytes());
    out[24..32].copy_from_slice(&v.d.to_le_bytes());
    Ok(out)
}

/// Unpack 32-byte buffer into validated `SL_2(F_p)` state (fail-closed on range/det).
#[inline(always)]
pub fn sl2_unpack_bytes(buf: &[u8]) -> Result<Sl2Matrix, &'static str> {
    if buf.len() != SL2_BYTES_PER_PAGE {
        return Err("sl2_unpack_bad_len");
    }
    let a = u64::from_le_bytes(buf[0..8].try_into().unwrap());
    let b = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let c = u64::from_le_bytes(buf[16..24].try_into().unwrap());
    let d = u64::from_le_bytes(buf[24..32].try_into().unwrap());
    sl2_validate(Sl2Matrix { a, b, c, d })
}

/// Exact `O(k)` adjugate rollback: given `P_t = G_t ... G_{t-k+1} P_{t-k}` and
/// `rejected_generators = [G_{t-k+1}, ..., G_t]`, recovers `P_{t-k}` with `0` drift.
pub fn sl2_rollback_prefix(
    p_current: Sl2Matrix,
    rejected_generators: &[Sl2Matrix],
) -> Result<Sl2Matrix, &'static str> {
    let mut acc = sl2_validate(p_current)?;
    for &g in rejected_generators.iter().rev() {
        let g_inv = sl2_adjugate_inv(g)?;
        acc = sl2_mul(g_inv, acc);
    }
    Ok(acc)
}

/// Backward algebraic page repair in `SL_2(F_{2^61-1})` with fail-closed cold-tier check.
///
/// Given a chain where `P_end = H_{N-1} ... H_{j+1} * H_j * P_prev`:
/// 1. Unrolls `suffix_pages = [H_{j+1}, ..., H_{N-1}]` backward via exact adjugate inverse:
///    `P_at_page = H_{j+1}^{-1} ... H_{N-1}^{-1} * P_end = H_j * P_prev`.
/// 2. Recovers the unique exact page holonomy `H_j = P_at_page * P_prev^{-1}`.
/// 3. If `cold_candidate` is provided (from cold-tier NVMe/DRAM reload), validates
///    `det(H_cand) == 1`, checks `sl2_residual(H_j, H_cand) == 0`, and verifies exact
///    forward closure back to `P_end`. Rejects any torn write, multi-bit flip, or tamper!
pub fn repair_page_backward(
    p_end: Sl2Matrix,
    p_prev: Sl2Matrix,
    suffix_pages: &[Sl2Matrix],
    cold_candidate: Option<Sl2Matrix>,
) -> Result<RepairPageResult, &'static str> {
    let p_end_v = sl2_validate(p_end)?;
    let p_prev_v = sl2_validate(p_prev)?;
    let p_at_page = sl2_rollback_prefix(p_end_v, suffix_pages)?;
    let p_prev_inv = sl2_adjugate_inv(p_prev_v)?;
    let expected_page_h = sl2_mul(p_at_page, p_prev_inv);
    sl2_validate(expected_page_h)?;

    if let Some(cand_raw) = cold_candidate {
        let cand = sl2_validate(cand_raw).map_err(|_| "corrupted_cold_tier_invalid_sl2")?;
        let res = sl2_residual(expected_page_h, cand);
        if res != 0 {
            return Err("corrupted_cold_tier_holonomy_mismatch");
        }
        // Verify forward closure P_rebuilt == P_end
        let mut rebuilt = sl2_mul(cand, p_prev_v);
        for &h_s in suffix_pages {
            rebuilt = sl2_mul(h_s, rebuilt);
        }
        if sl2_residual(p_end_v, rebuilt) != 0 {
            return Err("corrupted_cold_tier_forward_closure_mismatch");
        }
        return Ok(RepairPageResult {
            expected_page_h,
            prefix_at_page: p_at_page,
            residual: 0,
            verified: true,
        });
    }

    Ok(RepairPageResult {
        expected_page_h,
        prefix_at_page: p_at_page,
        residual: 0,
        verified: true,
    })
}

/// Repair from raw 32-byte cold-tier header buffer (catches torn writes / bit-flips fail-closed).
pub fn repair_page_backward_from_bytes(
    p_end: Sl2Matrix,
    p_prev: Sl2Matrix,
    suffix_pages: &[Sl2Matrix],
    cold_header_bytes: &[u8],
) -> Result<RepairPageResult, &'static str> {
    let cand = sl2_unpack_bytes(cold_header_bytes)
        .map_err(|_| "corrupted_cold_tier_header_bytes")?;
    repair_page_backward(p_end, p_prev, suffix_pages, Some(cand))
}

// =============================================================================
// Zero-Dependency FIPS 180-4 SHA-256 & RFC 2104 HMAC-SHA256
// =============================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const SHA256_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// Streaming pure-Rust SHA-256 hasher (zero external dependencies).
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    #[inline(always)]
    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let j = i * 4;
            w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let blk = self.buf;
            Self::compress(&mut self.state, &blk);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        Self::compress(&mut self.state, &blk);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

/// One-shot SHA-256 digest.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

/// RFC 2104 HMAC-SHA256.
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let kh = sha256(key);
        k_block[..32].copy_from_slice(&kh);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0u8; 64];
    let mut opad = [0u8; 64];
    for i in 0..64 {
        ipad[i] = k_block[i] ^ 0x36;
        opad[i] = k_block[i] ^ 0x5c;
    }
    let mut inner = Sha256::new();
    inner.update(&ipad);
    inner.update(msg);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(&inner_digest);
    outer.finalize()
}

/// Uppercase hex formatting of a 32-byte SHA-256 digest.
pub fn hex_upper(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

/// Derive exact keyed `SL_2(F_{2^61-1})` generator from `(session_key, canonical_event_bytes)`,
/// bit-for-bit identical to `src/kv/holonomy_custody_v87_sl2_spin4.py::sl2_generator_from_event`.
pub fn sl2_generator_from_canonical_bytes(
    session_key: &[u8],
    canonical_msg: &[u8],
) -> Result<Sl2Matrix, &'static str> {
    if session_key.is_empty() {
        return Err("empty_session_key_forbidden");
    }
    let digest = hmac_sha256(session_key, canonical_msg);
    const PM1: u128 = (P_MERSENNE_61 - 1) as u128;
    let u_raw = u128::from_le_bytes(digest[0..16].try_into().unwrap());
    let v_raw = u128::from_le_bytes(digest[16..32].try_into().unwrap());
    let u = ((u_raw % PM1) + 1) as u64;
    let v = ((v_raw % PM1) + 1) as u64;
    Ok(sl2_unipotent_product(u, v))
}

/// Fast deterministic SplitMix64 PRNG for swarm DST seeds and BUGGIFY triggers.
#[derive(Clone, Copy, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline(always)]
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline(always)]
    pub fn gen_range(&mut self, upper: u64) -> u64 {
        debug_assert!(upper > 0);
        self.next_u64() % upper
    }

    #[inline(always)]
    pub fn buggify(&mut self, numerator: u64, denominator: u64) -> bool {
        self.gen_range(denominator) < numerator
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mod_p_boundaries() {
        let p = P_MERSENNE_61 as u128;
        let cases: [u128; 10] = [
            0,
            1,
            p - 1,
            p,
            p + 1,
            2 * p,
            2 * p + 12345,
            (p - 1) * (p - 1),
            2 * (p - 1) * (p - 1),
            u128::MAX,
        ];
        for x in cases {
            assert_eq!(mod_p_u128(x), (x % p) as u64, "mismatch for x={x}");
        }
    }

    #[test]
    fn test_sha256_and_hmac_vectors() {
        assert_eq!(
            hex_upper(&sha256(b"")),
            "E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855"
        );
        assert_eq!(
            hex_upper(&sha256(b"abc")),
            "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD"
        );
        // RFC 4231 Test Case 2
        assert_eq!(
            hex_upper(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
            "5BDCC146BF60754E6A042426089575C75A003F089D2739839DEC58B964EC3843"
        );
    }

    #[test]
    fn test_sl2_rollback_and_repair_backward() {
        let key = b"jufo_v87_default_ephemeral_session_key_v1";
        let mut pages = Vec::new();
        let mut prefixes = vec![SL2_EYE];
        let mut acc = SL2_EYE;
        for i in 0..8usize {
            let msg = format!("{DEFAULT_SL2_SALT}|role=kv_tok|val=tok_{i}|turn=0");
            let g = sl2_generator_from_canonical_bytes(key, msg.as_bytes()).unwrap();
            assert_eq!(sl2_det(g), 1);
            acc = sl2_mul(g, acc);
            assert_eq!(sl2_det(acc), 1);
            pages.push(g);
            prefixes.push(acc);
        }
        // Full rollback k=T
        let rb_full = sl2_rollback_prefix(acc, &pages).unwrap();
        assert_eq!(sl2_residual(SL2_EYE, rb_full), 0);

        // Repair page j=3 backward
        let j = 3;
        let rep = repair_page_backward(acc, prefixes[j], &pages[j + 1..], Some(pages[j])).unwrap();
        assert_eq!(rep.residual, 0);
        assert_eq!(sl2_residual(pages[j], rep.expected_page_h), 0);

        // Corrupted cold-tier candidate must fail closed
        let mut bad_bytes = sl2_pack_bytes(pages[j]).unwrap();
        bad_bytes[7] ^= 0x05;
        assert!(repair_page_backward_from_bytes(acc, prefixes[j], &pages[j + 1..], &bad_bytes).is_err());
    }
}
