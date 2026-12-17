set pagination off
set confirm off
set breakpoint pending on
break _Z9proc_app2R18V3DPluginCallback2R9PARA_APP2RK7QString
commands
silent
set $para = $rsi
if *(int*)($para+0x38) != 2
  echo ERROR: unexpected original cnn_type\n
  quit 91
end
set {int}($para+0x38) = 3
printf "EXPERIMENT cnn_type override: 2 -> %d\n", *(int*)($para+0x38)
disable 1
continue
end
run
