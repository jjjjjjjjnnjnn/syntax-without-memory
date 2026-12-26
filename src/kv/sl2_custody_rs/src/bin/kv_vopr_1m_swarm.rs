//! V89 Track 4A Pure-Rust 1,000,000-Seed TigerBeetle-Style Swarm DST & Cross-Verifier.
//!
//! Zero external dependencies (`std` + `sl2_custody_rs` only).
//! Supports:
//! 1. `--mode dst` (default): Executes `seeds` independent KV-VOPR seeds across `workers`
//!    OS threads (`w=1,4,8`) with block-aligned deterministic ordering so `ledger.jsonl` and
//!    `ledger_sha256` are 100% bit-identical across all thread counts.
//! 2. `--mode cross-verify`: Reads canonical `(session_key_hex, msg_utf8, page_idx)` vectors
//!    from stdin/file and outputs exact `SL_2(F_{2^61-1})` transitions + `repair_page_backward`
//!    results for bit-for-bit verification against `holonomy_custody_v87_sl2_spin4.py`.

use sl2_custody_rs::{
    hex_upper, repair_page_backward, repair_page_backward_from_bytes, sl2_det,
    sl2_generator_from_canonical_bytes, sl2_mul, sl2_pack_bytes, sl2_residual,
    sl2_rollback_prefix, sl2_unpack_bytes, Sha256, Sl2Matrix, SplitMix64, DEFAULT_SL2_SALT,
    P_MERSENNE_61, SL2_BYTES_PER_PAGE, SL2_EYE,
};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::thread;
use std::time::Instant;

const SCHEMA_VERSION: &str = "jufo.v89.kv_vopr_1m_swarm_dst/1";

#[derive(Default, Clone)]
struct BlockMetrics {
    seed_start: u64,
    seed_end: u64,
    n_seeds: u64,
    safety_faults: u64,
    silent_corruptions: u64,
    sl2_det_violations: u64,
    max_sl2_int_residual: u64,
    benign_checks: u64,
    benign_false_rejects: u64,
    adversarial_checks: u64,
    adversarial_caught: u64,
    corrupted_repair_checks: u64,
    corrupted_repair_rejected: u64,
    buggify_c1_triggers: u64,
    buggify_full_rollback_triggers: u64,
    buggify_mid_fork_key_rotations: u64,
    buggify_nvme_torn_writes: u64,
    buggify_nvme_torn_writes_caught: u64,
    buggify_multi_bit_flips: u64,
    buggify_multi_bit_flips_caught: u64,
    order_swap_checks: u64,
    order_swap_caught: u64,
    wrong_key_checks: u64,
    wrong_key_caught: u64,
    ops_total: u64,
    block_digest_hex: String,
}

#[inline(always)]
fn derive_fast_event_gen(session_key: &[u8; 16], seed_idx: u64, tag: u8, pos: u32, val: u64) -> Sl2Matrix {
    // Compact canonical binary payload bound to session_key via HMAC-SHA256
    let mut msg = [0u8; 32];
    msg[0..8].copy_from_slice(b"v89_dst|");
    msg[8..16].copy_from_slice(&seed_idx.to_le_bytes());
    msg[16] = tag;
    msg[17..20].copy_from_slice(&[0x5A, 0xA5, 0x3C]);
    msg[20..24].copy_from_slice(&pos.to_le_bytes());
    msg[24..32].copy_from_slice(&val.to_le_bytes());
    sl2_generator_from_canonical_bytes(session_key, &msg).expect("non-empty key")
}

fn run_block(base_seed: u64, blk_start: u64, blk_end: u64) -> BlockMetrics {
    let mut m = BlockMetrics {
        seed_start: blk_start,
        seed_end: blk_end,
        n_seeds: blk_end - blk_start,
        ..Default::default()
    };
    let mut blk_hasher = Sha256::new();
    let mut page_holonomies: Vec<Sl2Matrix> = Vec::with_capacity(16);
    let mut page_prefixes: Vec<Sl2Matrix> = Vec::with_capacity(17);
    let mut tok_gens_b1: Vec<Sl2Matrix> = Vec::with_capacity(16);
    let mut tok_hist_b1: Vec<Sl2Matrix> = Vec::with_capacity(17);

    for seed_idx in blk_start..blk_end {
        let mix = base_seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (seed_idx.wrapping_add(1)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mut rng = SplitMix64::new(mix);

        // TigerBeetle-style per-seed swarm fault subsetting bitmask (at least 2 fault families active per seed)
        let swarm_mask: u64 = (rng.next_u64() & 0x3F) | 0x03;

        // BUGGIFY boundary triggers
        let trig_c1 = rng.buggify(1, 8); // 12.5%: page size C=1 boundary
        let trig_full_rb = rng.buggify(1, 6); // 16.7%: full rollback k=T back to SL2_EYE
        let trig_key_rot = rng.buggify(1, 5); // 20.0%: mid-fork session key rotation
        let trig_torn = (swarm_mask & 0x01) != 0;
        let trig_multibit = (swarm_mask & 0x02) != 0;

        let page_cap_c: usize = if trig_c1 {
            m.buggify_c1_triggers += 1;
            1
        } else {
            match rng.gen_range(4) {
                0 => 2,
                1 => 4,
                2 => 8,
                _ => 16,
            }
        };

        let mut sess_key = [0u8; 16];
        sess_key[0..8].copy_from_slice(&base_seed.to_le_bytes());
        sess_key[8..16].copy_from_slice(&seed_idx.to_le_bytes());

        let mut rotated_key = [0u8; 16];
        rotated_key[0..8].copy_from_slice(&(base_seed ^ 0x55AA_55AA_55AA_55AA).to_le_bytes());
        rotated_key[8..16].copy_from_slice(&(seed_idx ^ 0xA5A5_5A5A_1234_5678).to_le_bytes());

        let mut wrong_key = [0u8; 16];
        wrong_key[0..8].copy_from_slice(&(base_seed ^ 0xFF).to_le_bytes());
        wrong_key[8..16].copy_from_slice(&(seed_idx ^ 0xF00D_CAFE).to_le_bytes());

        let mut seed_fault = false;

        // Number of pages: 3..=6
        let n_pages: usize = 3 + (rng.gen_range(4) as usize);
        let toks_per_page: usize = if page_cap_c == 1 {
            1
        } else {
            1 + (rng.gen_range(2) as usize) // keep total fast while exercising multi-token pages
        };

        page_holonomies.clear();
        page_prefixes.clear();
        page_prefixes.push(SL2_EYE);
        tok_gens_b1.clear();
        tok_hist_b1.clear();
        tok_hist_b1.push(SL2_EYE);

        let mut acc_b0 = SL2_EYE;
        let mut tok_pos: u32 = 0;

        // 1. PUSH / PAGE SEALING
        for p_idx in 0..n_pages {
            let mut h_page = SL2_EYE;
            for _ in 0..toks_per_page {
                let val = rng.next_u64();
                let g = derive_fast_event_gen(&sess_key, seed_idx, 1, tok_pos, val);
                if sl2_det(g) != 1 {
                    m.sl2_det_violations += 1;
                    seed_fault = true;
                }
                h_page = sl2_mul(g, h_page);
                acc_b0 = sl2_mul(g, acc_b0);
                if sl2_det(acc_b0) != 1 {
                    m.sl2_det_violations += 1;
                    seed_fault = true;
                }
                tok_gens_b1.push(g);
                tok_hist_b1.push(acc_b0);
                tok_pos += 1;
                m.ops_total += 1;
            }
            page_holonomies.push(h_page);
            page_prefixes.push(acc_b0);
            // Verify page composition associativity: h_page * prev_prefix == acc_b0
            let assoc = sl2_mul(h_page, page_prefixes[p_idx]);
            let assoc_res = sl2_residual(acc_b0, assoc);
            if assoc_res > m.max_sl2_int_residual {
                m.max_sl2_int_residual = assoc_res;
            }
            m.benign_checks += 1;
            if assoc_res != 0 {
                m.benign_false_rejects += 1;
                seed_fault = true;
            }
        }

        // 2. FORK + OPTIONAL MID-FORK KEY ROTATION (BUGGIFY)
        let fork_len = tok_gens_b1.len();
        let mut acc_b1 = acc_b0;
        let b1_key = if trig_key_rot {
            m.buggify_mid_fork_key_rotations += 1;
            &rotated_key
        } else {
            &sess_key
        };
        let n_post_fork: usize = 2 + (rng.gen_range(2) as usize);
        let mut b1_post_vals = [0u64; 4];
        for step in 0..n_post_fork {
            let val = rng.next_u64();
            b1_post_vals[step] = val;
            let g = derive_fast_event_gen(b1_key, seed_idx, 2, tok_pos, val);
            acc_b1 = sl2_mul(g, acc_b1);
            tok_gens_b1.push(g);
            tok_hist_b1.push(acc_b1);
            tok_pos += 1;
            m.ops_total += 1;
        }

        // If mid-fork key rotation fired, verify pre-rotation key CANNOT forge post-rotation state
        if trig_key_rot {
            let mut forged = acc_b0;
            for step in 0..n_post_fork {
                let g_old = derive_fast_event_gen(
                    &sess_key,
                    seed_idx,
                    2,
                    (fork_len + step) as u32,
                    b1_post_vals[step],
                );
                forged = sl2_mul(g_old, forged);
            }
            m.adversarial_checks += 1;
            m.wrong_key_checks += 1;
            if sl2_residual(acc_b1, forged) > 0 {
                m.adversarial_caught += 1;
                m.wrong_key_caught += 1;
            } else {
                m.silent_corruptions += 1;
                seed_fault = true;
            }
        }

        // 3. SPECULATIVE ROLLBACK (with BUGGIFY k=T full rollback!)
        let total_b1 = tok_gens_b1.len();
        let k_rb: usize = if trig_full_rb {
            m.buggify_full_rollback_triggers += 1;
            total_b1
        } else {
            1 + (rng.gen_range(total_b1 as u64) as usize)
        };
        let target_idx = total_b1 - k_rb;
        let rb_res_val = match sl2_rollback_prefix(acc_b1, &tok_gens_b1[target_idx..]) {
            Ok(restored) => {
                if sl2_det(restored) != 1 {
                    m.sl2_det_violations += 1;
                    seed_fault = true;
                }
                sl2_residual(tok_hist_b1[target_idx], restored)
            }
            Err(_) => {
                seed_fault = true;
                1
            }
        };
        m.ops_total += 1;
        if rb_res_val > m.max_sl2_int_residual {
            m.max_sl2_int_residual = rb_res_val;
        }
        m.benign_checks += 1;
        if rb_res_val != 0 {
            m.benign_false_rejects += 1;
            seed_fault = true;
        }

        // 4. BACKWARD PAGE REPAIR (benign + corrupted cold-tier rejection)
        let repair_j = rng.gen_range(n_pages as u64) as usize;
        let p_end_b0 = page_prefixes[n_pages];
        let p_prev_j = page_prefixes[repair_j];
        let suffix_j = &page_holonomies[repair_j + 1..];
        let true_page_j = page_holonomies[repair_j];

        // 4a. Benign uncorrupted cold-tier page reload MUST succeed with 0 residual
        m.benign_checks += 1;
        m.ops_total += 1;
        match repair_page_backward(p_end_b0, p_prev_j, suffix_j, Some(true_page_j)) {
            Ok(rep) => {
                if rep.residual > m.max_sl2_int_residual {
                    m.max_sl2_int_residual = rep.residual;
                }
                if rep.residual != 0 || sl2_residual(true_page_j, rep.expected_page_h) != 0 {
                    m.benign_false_rejects += 1;
                    seed_fault = true;
                }
            }
            Err(_) => {
                m.benign_false_rejects += 1;
                seed_fault = true;
            }
        }

        // 4b. Corrupted cold-tier repair: NVMe torn write (partial overwrite of 32B header)
        let true_hdr = sl2_pack_bytes(true_page_j).unwrap();
        let other_hdr = sl2_pack_bytes(acc_b1).unwrap();
        if trig_torn {
            m.buggify_nvme_torn_writes += 1;
            m.corrupted_repair_checks += 1;
            m.adversarial_checks += 1;
            let split_byte = 1 + (rng.gen_range(31) as usize);
            let mut torn_hdr = true_hdr;
            if rng.gen_range(2) == 0 {
                // Partial overwrite with different page's bytes
                torn_hdr[split_byte..].copy_from_slice(&other_hdr[split_byte..]);
                if torn_hdr == true_hdr {
                    torn_hdr[split_byte] ^= 0x81;
                }
            } else {
                // Zero-filled torn tail (power-loss NVMe flush)
                for b in &mut torn_hdr[split_byte..] {
                    *b = 0;
                }
                if torn_hdr == true_hdr {
                    torn_hdr[split_byte] ^= 0xFF;
                }
            }
            m.ops_total += 1;
            if repair_page_backward_from_bytes(p_end_b0, p_prev_j, suffix_j, &torn_hdr).is_err() {
                m.buggify_nvme_torn_writes_caught += 1;
                m.corrupted_repair_rejected += 1;
                m.adversarial_caught += 1;
            } else {
                m.silent_corruptions += 1;
                seed_fault = true;
            }
        }

        // 4c. Corrupted cold-tier repair: multi-bit flips (2..=12 distinct bits flipped)
        if trig_multibit {
            m.buggify_multi_bit_flips += 1;
            m.corrupted_repair_checks += 1;
            m.adversarial_checks += 1;
            let mut flipped_hdr = true_hdr;
            let n_flips = 2 + (rng.gen_range(11) as usize);
            let mut flipped_any = false;
            for _ in 0..n_flips {
                let bp = rng.gen_range(256) as usize;
                flipped_hdr[bp >> 3] ^= 1u8 << (bp & 7);
            }
            if flipped_hdr == true_hdr {
                flipped_hdr[0] ^= 0x03;
            } else {
                flipped_any = true;
            }
            let _ = flipped_any;
            m.ops_total += 1;
            if repair_page_backward_from_bytes(p_end_b0, p_prev_j, suffix_j, &flipped_hdr).is_err() {
                m.buggify_multi_bit_flips_caught += 1;
                m.corrupted_repair_rejected += 1;
                m.adversarial_caught += 1;
            } else {
                m.silent_corruptions += 1;
                seed_fault = true;
            }
        }

        // 5. NON-ABELIAN ORDER SWAP (swarm subset bit 2)
        if (swarm_mask & 0x04) != 0 && tok_gens_b1.len() >= 2 {
            let i_sw = rng.gen_range((tok_gens_b1.len() - 1) as u64) as usize;
            let j_sw = i_sw + 1 + (rng.gen_range((tok_gens_b1.len() - 1 - i_sw) as u64) as usize);
            let mut sw_acc = SL2_EYE;
            for idx in 0..tok_gens_b1.len() {
                let g = if idx == i_sw {
                    tok_gens_b1[j_sw]
                } else if idx == j_sw {
                    tok_gens_b1[i_sw]
                } else {
                    tok_gens_b1[idx]
                };
                sw_acc = sl2_mul(g, sw_acc);
            }
            m.order_swap_checks += 1;
            m.adversarial_checks += 1;
            m.ops_total += 1;
            if sl2_residual(acc_b1, sw_acc) > 0 {
                m.order_swap_caught += 1;
                m.adversarial_caught += 1;
            } else {
                m.silent_corruptions += 1;
                seed_fault = true;
            }
        }

        // 6. CROSS-SESSION WRONG KEY REPLAY (swarm subset bit 3)
        if (swarm_mask & 0x08) != 0 {
            let g_wrong = derive_fast_event_gen(&wrong_key, seed_idx, 1, 0, rng.next_u64());
            let mut wrong_acc = g_wrong;
            for &g in &tok_gens_b1[1..] {
                wrong_acc = sl2_mul(g, wrong_acc);
            }
            m.wrong_key_checks += 1;
            m.adversarial_checks += 1;
            m.ops_total += 1;
            if sl2_residual(acc_b1, wrong_acc) > 0 {
                m.wrong_key_caught += 1;
                m.adversarial_caught += 1;
            } else {
                m.silent_corruptions += 1;
                seed_fault = true;
            }
        }

        // 7. 32B PACK/UNPACK ROUNDTRIP BENIGN CHECK
        let packed_b1 = sl2_pack_bytes(acc_b1).unwrap();
        m.benign_checks += 1;
        match sl2_unpack_bytes(&packed_b1) {
            Ok(unpacked) => {
                let r = sl2_residual(acc_b1, unpacked);
                if r > m.max_sl2_int_residual {
                    m.max_sl2_int_residual = r;
                }
                if r != 0 {
                    m.benign_false_rejects += 1;
                    seed_fault = true;
                }
            }
            Err(_) => {
                m.benign_false_rejects += 1;
                seed_fault = true;
            }
        }

        if seed_fault {
            m.safety_faults += 1;
        }

        // Cryptographically bind every single seed's exact final state into block digest
        blk_hasher.update(&seed_idx.to_le_bytes());
        blk_hasher.update(&packed_b1);
        blk_hasher.update(&true_hdr);
        blk_hasher.update(&(rb_res_val as u32).to_le_bytes());
        blk_hasher.update(&(seed_fault as u32).to_le_bytes());
    }

    m.block_digest_hex = hex_upper(&blk_hasher.finalize());
    m
}

fn hex_decode(hex: &str) -> Result<Vec<u8>, String> {
    let bytes = hex.as_bytes();
    if bytes.len() % 2 != 0 {
        return Err("odd hex length".to_string());
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let val = |c: u8| -> Result<u8, String> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(format!("invalid hex char {c}")),
        }
    };
    for i in (0..bytes.len()).step_by(2) {
        let hi = val(bytes[i])?;
        let lo = val(bytes[i + 1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

/// Cross-verify mode:
/// Reads lines from stdin:
/// - `GEN <key_hex> <msg_hex>` -> prints `a b c d`
/// - `MUL <a1> <b1> <c1> <d1> <a2> <b2> <c2> <d2>` -> prints `a b c d`
/// - `INV <a> <b> <c> <d>` -> prints `a b c d`
/// - `REPAIR <pe_a> <pe_b> <pe_c> <pe_d> <pp_a> <pp_b> <pp_c> <pp_d> <n_suf> [s_a s_b s_c s_d ...] <cand_a> <cand_b> <cand_c> <cand_d>` -> prints `OK a b c d` or `ERR <reason>`
fn run_cross_verify_stdin() -> i32 {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    for line_res in BufReader::new(stdin.lock()).lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                eprintln!("stdin read error: {e}");
                return 2;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        match parts[0] {
            "GEN" if parts.len() == 3 => {
                let key = hex_decode(parts[1]).unwrap();
                let msg = hex_decode(parts[2]).unwrap();
                let g = sl2_generator_from_canonical_bytes(&key, &msg).unwrap();
                writeln!(out, "{} {} {} {}", g.a, g.b, g.c, g.d).unwrap();
            }
            "MUL" if parts.len() == 9 => {
                let x = Sl2Matrix {
                    a: parts[1].parse().unwrap(),
                    b: parts[2].parse().unwrap(),
                    c: parts[3].parse().unwrap(),
                    d: parts[4].parse().unwrap(),
                };
                let y = Sl2Matrix {
                    a: parts[5].parse().unwrap(),
                    b: parts[6].parse().unwrap(),
                    c: parts[7].parse().unwrap(),
                    d: parts[8].parse().unwrap(),
                };
                let z = sl2_mul(x, y);
                writeln!(out, "{} {} {} {}", z.a, z.b, z.c, z.d).unwrap();
            }
            "INV" if parts.len() == 5 => {
                let x = Sl2Matrix {
                    a: parts[1].parse().unwrap(),
                    b: parts[2].parse().unwrap(),
                    c: parts[3].parse().unwrap(),
                    d: parts[4].parse().unwrap(),
                };
                let inv = sl2_custody_rs::sl2_adjugate_inv(x).unwrap();
                writeln!(out, "{} {} {} {}", inv.a, inv.b, inv.c, inv.d).unwrap();
            }
            "REPAIR" if parts.len() >= 14 => {
                let pe = Sl2Matrix {
                    a: parts[1].parse().unwrap(),
                    b: parts[2].parse().unwrap(),
                    c: parts[3].parse().unwrap(),
                    d: parts[4].parse().unwrap(),
                };
                let pp = Sl2Matrix {
                    a: parts[5].parse().unwrap(),
                    b: parts[6].parse().unwrap(),
                    c: parts[7].parse().unwrap(),
                    d: parts[8].parse().unwrap(),
                };
                let n_suf: usize = parts[9].parse().unwrap();
                let mut suf = Vec::with_capacity(n_suf);
                let mut idx = 10;
                for _ in 0..n_suf {
                    suf.push(Sl2Matrix {
                        a: parts[idx].parse().unwrap(),
                        b: parts[idx + 1].parse().unwrap(),
                        c: parts[idx + 2].parse().unwrap(),
                        d: parts[idx + 3].parse().unwrap(),
                    });
                    idx += 4;
                }
                let cand = Sl2Matrix {
                    a: parts[idx].parse().unwrap(),
                    b: parts[idx + 1].parse().unwrap(),
                    c: parts[idx + 2].parse().unwrap(),
                    d: parts[idx + 3].parse().unwrap(),
                };
                match repair_page_backward(pe, pp, &suf, Some(cand)) {
                    Ok(rep) => writeln!(
                        out,
                        "OK {} {} {} {}",
                        rep.expected_page_h.a,
                        rep.expected_page_h.b,
                        rep.expected_page_h.c,
                        rep.expected_page_h.d
                    )
                    .unwrap(),
                    Err(e) => writeln!(out, "ERR {e}").unwrap(),
                }
            }
            _ => {
                eprintln!("unknown command: {trimmed}");
                return 2;
            }
        }
    }
    out.flush().unwrap();
    0
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut mode = "dst".to_string();
    let mut seeds: u64 = 1_000_000;
    let mut workers: usize = 8;
    let mut base_seed: u64 = 20261215;
    let mut block_size: u64 = 1000;
    let mut ledger_out: Option<PathBuf> = None;
    let mut summary_out: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                i += 1;
                mode = args[i].clone();
            }
            "--seeds" => {
                i += 1;
                seeds = args[i].parse().expect("invalid --seeds");
            }
            "--workers" => {
                i += 1;
                workers = args[i].parse().expect("invalid --workers");
            }
            "--base-seed" => {
                i += 1;
                base_seed = args[i].parse().expect("invalid --base-seed");
            }
            "--block-size" => {
                i += 1;
                block_size = args[i].parse().expect("invalid --block-size");
            }
            "--ledger-out" => {
                i += 1;
                ledger_out = Some(PathBuf::from(&args[i]));
            }
            "--summary-out" => {
                i += 1;
                summary_out = Some(PathBuf::from(&args[i]));
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    if mode == "cross-verify" {
        std::process::exit(run_cross_verify_stdin());
    }

    let t0 = Instant::now();
    let eff_block_size = block_size.min(seeds).max(1);
    let n_blocks = ((seeds + eff_block_size - 1) / eff_block_size) as usize;
    let eff_workers = workers.max(1).min(n_blocks);

    let mut all_blocks: Vec<BlockMetrics> = Vec::with_capacity(n_blocks);
    let blocks_per_worker = (n_blocks + eff_workers - 1) / eff_workers;

    thread::scope(|s| {
        let mut handles = Vec::with_capacity(eff_workers);
        for w in 0..eff_workers {
            let b_lo = w * blocks_per_worker;
            let b_hi = (b_lo + blocks_per_worker).min(n_blocks);
            if b_lo >= b_hi {
                continue;
            }
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(b_hi - b_lo);
                for b_idx in b_lo..b_hi {
                    let s_lo = (b_idx as u64) * eff_block_size;
                    let s_hi = (s_lo + eff_block_size).min(seeds);
                    local.push(run_block(base_seed, s_lo, s_hi));
                }
                local
            }));
        }
        for h in handles {
            all_blocks.extend(h.join().expect("worker thread panicked"));
        }
    });

    all_blocks.sort_by_key(|b| b.seed_start);

    // Build deterministic ledger.jsonl bytes and compute SHA-256
    let mut ledger_hasher = Sha256::new();
    let mut ledger_writer: Option<BufWriter<File>> = ledger_out.as_ref().map(|p| {
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("create ledger dir");
        }
        BufWriter::new(File::create(p).expect("create ledger file"))
    });

    let mut total_seeds = 0u64;
    let mut safety_faults = 0u64;
    let mut silent_corruptions = 0u64;
    let mut sl2_det_violations = 0u64;
    let mut max_sl2_int_residual = 0u64;
    let mut benign_checks = 0u64;
    let mut benign_false_rejects = 0u64;
    let mut adversarial_checks = 0u64;
    let mut adversarial_caught = 0u64;
    let mut corrupted_repair_checks = 0u64;
    let mut corrupted_repair_rejected = 0u64;
    let mut buggify_c1_triggers = 0u64;
    let mut buggify_full_rollback_triggers = 0u64;
    let mut buggify_mid_fork_key_rotations = 0u64;
    let mut buggify_nvme_torn_writes = 0u64;
    let mut buggify_nvme_torn_writes_caught = 0u64;
    let mut buggify_multi_bit_flips = 0u64;
    let mut buggify_multi_bit_flips_caught = 0u64;
    let mut order_swap_checks = 0u64;
    let mut order_swap_caught = 0u64;
    let mut wrong_key_checks = 0u64;
    let mut wrong_key_caught = 0u64;
    let mut ops_total = 0u64;

    for (idx, b) in all_blocks.iter().enumerate() {
        total_seeds += b.n_seeds;
        safety_faults += b.safety_faults;
        silent_corruptions += b.silent_corruptions;
        sl2_det_violations += b.sl2_det_violations;
        if b.max_sl2_int_residual > max_sl2_int_residual {
            max_sl2_int_residual = b.max_sl2_int_residual;
        }
        benign_checks += b.benign_checks;
        benign_false_rejects += b.benign_false_rejects;
        adversarial_checks += b.adversarial_checks;
        adversarial_caught += b.adversarial_caught;
        corrupted_repair_checks += b.corrupted_repair_checks;
        corrupted_repair_rejected += b.corrupted_repair_rejected;
        buggify_c1_triggers += b.buggify_c1_triggers;
        buggify_full_rollback_triggers += b.buggify_full_rollback_triggers;
        buggify_mid_fork_key_rotations += b.buggify_mid_fork_key_rotations;
        buggify_nvme_torn_writes += b.buggify_nvme_torn_writes;
        buggify_nvme_torn_writes_caught += b.buggify_nvme_torn_writes_caught;
        buggify_multi_bit_flips += b.buggify_multi_bit_flips;
        buggify_multi_bit_flips_caught += b.buggify_multi_bit_flips_caught;
        order_swap_checks += b.order_swap_checks;
        order_swap_caught += b.order_swap_caught;
        wrong_key_checks += b.wrong_key_checks;
        wrong_key_caught += b.wrong_key_caught;
        ops_total += b.ops_total;

        let line = format!(
            "{{\"block_index\":{},\"schema\":\"{}\",\"base_seed\":{},\"seed_start\":{},\"seed_end\":{},\"n_seeds\":{},\"safety_faults\":{},\"silent_corruptions\":{},\"sl2_det_violations\":{},\"max_sl2_int_residual\":{},\"benign_checks\":{},\"benign_false_rejects\":{},\"adversarial_checks\":{},\"adversarial_caught\":{},\"corrupted_repair_checks\":{},\"corrupted_repair_rejected\":{},\"buggify_c1\":{},\"buggify_full_rb\":{},\"buggify_key_rot\":{},\"buggify_torn\":{},\"buggify_multibit\":{},\"order_swap_checks\":{},\"order_swap_caught\":{},\"wrong_key_checks\":{},\"wrong_key_caught\":{},\"ops_total\":{},\"block_seed_digest_sha256\":\"{}\"}}\n",
            idx + 1,
            SCHEMA_VERSION,
            base_seed,
            b.seed_start,
            b.seed_end,
            b.n_seeds,
            b.safety_faults,
            b.silent_corruptions,
            b.sl2_det_violations,
            b.max_sl2_int_residual,
            b.benign_checks,
            b.benign_false_rejects,
            b.adversarial_checks,
            b.adversarial_caught,
            b.corrupted_repair_checks,
            b.corrupted_repair_rejected,
            b.buggify_c1_triggers,
            b.buggify_full_rollback_triggers,
            b.buggify_mid_fork_key_rotations,
            b.buggify_nvme_torn_writes,
            b.buggify_multi_bit_flips,
            b.order_swap_checks,
            b.order_swap_caught,
            b.wrong_key_checks,
            b.wrong_key_caught,
            b.ops_total,
            b.block_digest_hex
        );
        ledger_hasher.update(line.as_bytes());
        if let Some(ref mut w) = ledger_writer {
            w.write_all(line.as_bytes()).expect("write ledger");
        }
    }
    if let Some(ref mut w) = ledger_writer {
        w.flush().expect("flush ledger");
    }

    let ledger_sha256 = hex_upper(&ledger_hasher.finalize());
    let wall_s = t0.elapsed().as_secs_f64();
    let seeds_per_sec = (total_seeds as f64) / wall_s.max(1e-9);
    let benign_frr = if benign_checks > 0 {
        (benign_false_rejects as f64) / (benign_checks as f64)
    } else {
        0.0
    };
    let adv_catch_rate = if adversarial_checks > 0 {
        (adversarial_caught as f64) / (adversarial_checks as f64)
    } else {
        0.0
    };
    let corrupted_repair_rejection_rate = if corrupted_repair_checks > 0 {
        (corrupted_repair_rejected as f64) / (corrupted_repair_checks as f64)
    } else {
        0.0
    };

    let all_gates_passed = total_seeds == seeds
        && safety_faults == 0
        && silent_corruptions == 0
        && sl2_det_violations == 0
        && max_sl2_int_residual == 0
        && benign_false_rejects == 0
        && adversarial_caught == adversarial_checks
        && corrupted_repair_rejected == corrupted_repair_checks
        && corrupted_repair_checks > 0;

    let summary_json = format!(
        "{{\n  \"schema\": \"{SCHEMA_VERSION}\",\n  \"engine\": \"rust_zero_dep_u128_sl2_m61\",\n  \"status\": \"{}\",\n  \"sl2_modulus_p\": \"{P_MERSENNE_61}\",\n  \"sl2_bytes_per_page\": {SL2_BYTES_PER_PAGE},\n  \"default_salt\": \"{DEFAULT_SL2_SALT}\",\n  \"base_seed\": {base_seed},\n  \"seeds_requested\": {seeds},\n  \"seeds_executed\": {total_seeds},\n  \"block_size\": {eff_block_size},\n  \"ledger_rows\": {},\n  \"workers_used\": {eff_workers},\n  \"safety_faults\": {safety_faults},\n  \"silent_corruptions\": {silent_corruptions},\n  \"sl2_det_violations\": {sl2_det_violations},\n  \"max_sl2_int_residual\": {max_sl2_int_residual},\n  \"benign_checks\": {benign_checks},\n  \"benign_false_rejects\": {benign_false_rejects},\n  \"benign_frr\": {benign_frr:.6},\n  \"adversarial_checks\": {adversarial_checks},\n  \"adversarial_caught\": {adversarial_caught},\n  \"adversarial_catch_rate\": {adv_catch_rate:.6},\n  \"corrupted_repair_checks\": {corrupted_repair_checks},\n  \"corrupted_repair_rejected\": {corrupted_repair_rejected},\n  \"corrupted_repair_rejection_rate\": {corrupted_repair_rejection_rate:.6},\n  \"buggify_triggers\": {{\n    \"c_eq_1_pages\": {buggify_c1_triggers},\n    \"k_eq_t_full_rollbacks\": {buggify_full_rollback_triggers},\n    \"mid_fork_key_rotations\": {buggify_mid_fork_key_rotations},\n    \"nvme_torn_writes\": {buggify_nvme_torn_writes},\n    \"nvme_torn_writes_caught\": {buggify_nvme_torn_writes_caught},\n    \"multi_bit_flips\": {buggify_multi_bit_flips},\n    \"multi_bit_flips_caught\": {buggify_multi_bit_flips_caught}\n  }},\n  \"order_swap_checks\": {order_swap_checks},\n  \"order_swap_caught\": {order_swap_caught},\n  \"wrong_key_checks\": {wrong_key_checks},\n  \"wrong_key_caught\": {wrong_key_caught},\n  \"total_operations_executed\": {ops_total},\n  \"all_gates_passed\": {all_gates_passed},\n  \"ledger_sha256\": \"{ledger_sha256}\",\n  \"wall_s_total\": {wall_s:.4},\n  \"seeds_per_sec\": {seeds_per_sec:.2}\n}}\n",
        if all_gates_passed {
            "pass_zero_faults"
        } else {
            "failed"
        },
        all_blocks.len(),
    );

    if let Some(ref p) = summary_out {
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("create summary dir");
        }
        fs::write(p, summary_json.as_bytes()).expect("write summary");
    }

    print!("{summary_json}");
    if !all_gates_passed {
        std::process::exit(1);
    }
}
