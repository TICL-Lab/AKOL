# Dry-run crash test (plain Julia): the process dies on the first call.
deposit!(args...) = exit(1)
