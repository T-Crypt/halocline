"""Add verifier counters after each timed window. Supply a Release checkout, output directory and image name."""
from pathlib import Path
import sys
from relink import build, change

root, out, name = sys.argv[1:]
source = 'src/models/qwen4exp/serve/qfn_decode.cpp'
code = '#include <sched.h>\n#include <sys/resource.h>\n' + (Path(root) / source).read_text()
line = "                std::fputc('\\n', draft_log);"
code = change(code, line, line + r'''
                const auto d = dec_snap();
                rusage usage{};
                if (getrusage(RUSAGE_THREAD, &usage) != 0) std::abort();
                std::fprintf(stderr, "S %d %d %ld %ld %ld %ld %.6f %.6f %.6f %.6f %.6f %.6f %.6f %lld %lld %lld %lld\n",
                             outv[0], sched_getcpu(), usage.ru_nvcsw, usage.ru_nivcsw, usage.ru_minflt, usage.ru_majflt,
                             d.wait - ds0.wait, d.pool - ds0.pool, d.host - ds0.host, d.plan - ds0.plan, d.actq - ds0.actq,
                             d.jobs - ds0.jobs, d.run - ds0.run, (long long)(d.misses - ds0.misses),
                             (long long)(d.entries - ds0.entries), (long long)(d.hits - ds0.hits), (long long)(d.pcie - ds0.pcie));''')
build(root, out, name, source, code)
