# Release 0.6.2 quality gate: Mistral 5 UD-Q8_K_XL, bf16 KV

2027-01-02. 100-chunk KLD of the 0.6.2 rc2 binary (`ddac8697`) against the Mistral 5 bf16 trunk base and the v0.6.0
run, on aphotic with the RTX 4090 at 350 W. Raw logs: `~/halo-gates/logs/kld-m5-q8-bf16-rc062/` on aphotic.

- Engine: `/home/tcrypt/halo-gates/rc062/bin/halocline`, sha256
  `ddac86970cc7e3c0454f6317befd8948d928d899672bad885cd7b1268915c641`.
- Pack: `/mnt/models/halocline/packs/NemoChonk-Nano-95B-UD-Q8_K_XL-vision.halo`, sha256
  `c334df5b0b83e4f1f6f16ca5eaab634d87a6a5b382eb40bbfc0d15f64c54dbfe`.
- Base: `/mnt/models/halocline/kld-bases/mistral5/mistral5-bf16-trunk-base.kld`, sha256
  `5aaa770c264c241bdc5ffb2db03779449c047044eaf376ebe67071079be8d3ee`.
- v0.6.0 rows compared: `/home/tcrypt/halo-gates/rel060/logs/kld-m5-q8-bf16-fix/rows.tsv`, sha256
  `1dd2c5df34b212e55e74e2044fca4e04b10dea19b03443bf77ab5d20d2c7426f`.
- Command: `halocline --model PACK --spec 0 --adapt-swaps 0 --max-context 4096 --kv bf16 --ppl-base BASE
  --ppl-out rows.tsv` (full line in [report.txt](report.txt)).
- Result ([report.txt](report.txt)): 100 chunks, 25,500 rows; PPL 6.9265 +/- 0.1074 (base 6.9232); KLD mean 0.00119,
  median 0.00041, p99 0.0131, max 0.3502; same top-1 98.57%; load 20 s, run 796.4 s.
- Row diff against the 0.6.0 run ([diff.txt](diff.txt)): 25,500 of 25,500 rows identical, same top-1 on 25,500,
  max |dNLL| 0.000000, max |dKLD| 0.000000, 0 changed top-1, block-bootstrap dKLD mean +0.00000.
- Environment and binary hashes: [env.txt](env.txt); progress and exit codes: [run.txt](run.txt), [run.log](run.log).
