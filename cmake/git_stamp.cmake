# Writes OUT with the checkout's short commit as HALO_BENCH_GIT and whether tracked files differ from it as
# HALO_BENCH_DIRTY.  The file is only rewritten when the commit
# changed, so an unchanged build recompiles nothing.
# A `git archive` tree has no .git: git itself wrote its commit into cmake/archive_commit.txt (export-subst in
# .gitattributes).  Git is not asked there, because a tree unpacked inside another repository would answer with that
# repository's commit.
set(_git "")
set(_dirty "")
if(EXISTS ${SRC}/.git)
  execute_process(COMMAND git -C ${SRC} rev-parse --short=10 HEAD
                  OUTPUT_VARIABLE _git OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  execute_process(COMMAND git -C ${SRC} status --porcelain --untracked-files=no
                  OUTPUT_VARIABLE _dirty OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
elseif(EXISTS ${SRC}/cmake/archive_commit.txt)
  file(STRINGS ${SRC}/cmake/archive_commit.txt _archive LIMIT_COUNT 1)
  if(_archive MATCHES "^[0-9a-f]+$")
    string(SUBSTRING "${_archive}" 0 10 _git)
  endif()
endif()
if(NOT _git)
  set(_git unknown)
endif()
if(_dirty)
  set(_dirty 1)
else()
  set(_dirty 0)
endif()
set(_text "#define HALO_BENCH_GIT \"${_git}\"\n#define HALO_BENCH_DIRTY ${_dirty}\n")
set(_old "")
if(EXISTS ${OUT})
  file(READ ${OUT} _old)
endif()
if(NOT _old STREQUAL _text)
  file(WRITE ${OUT} "${_text}")
endif()
