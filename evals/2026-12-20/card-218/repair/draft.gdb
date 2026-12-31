set pagination off
set confirm off
set print thread-events off
set disable-randomization off
set startup-with-shell off
set print frame-arguments none
break halo::prefill::Prefill::draft_kv
commands
silent
printf "TRACE209 entry\n"
enable 2
continue
end
break halo::prefill::detail::up_mix
disable 2
commands
silent
printf "TRACE209 mix\n"
bt 2
disable 2
continue
end
break halo::core::MtpDrafter::prefill
commands
silent
printf "TRACE209 fallback\n"
continue
end
run
