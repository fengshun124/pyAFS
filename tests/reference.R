# Regenerate tests/fixtures/afs*.csv.gz from the synthetic example order.
# Usage: Rscript tests/reference.R path/to/AFS.R output.csv order.csv [quantile] [span]
# https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/functions/AFS.R
args <- commandArgs(trailingOnly = TRUE)
source(args[1])
x <- read.csv(args[3])
# Capture the original fit's local variables without replacing any calculations.
trace("AFS", exit = quote({
    ref <<- data.frame(vertex = as.integer(seq_len(n) %in% Wa),
                       envelope = AS$intens/u, initial = B1/u,
                       selected = as.integer(seq_len(n) %in% index), blaze = B2/u)
}), print = FALSE)
q <- if (length(args) >= 4) as.numeric(args[4]) else 0.95
d <- if (length(args) >= 5) as.numeric(args[5]) else 0.25
ref_flux <- AFS(x, q=q, d=d)
write.csv(cbind(ref, normalized = ref_flux), args[2], row.names = FALSE)
