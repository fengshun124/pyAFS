# Regenerate tests/fixtures/alsfs*.csv.gz from the synthetic example order.
# Usage: Rscript tests/reference_alsfs.R path/to/ALSFS.R output.csv order.csv lab.csv [quantile] [span]
# https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/functions/ALSFS.R
args <- commandArgs(trailingOnly = TRUE)
source(args[1])
x <- read.csv(args[3])
lab <- read.csv(args[4])
trace("ALSFS", exit = quote({
    ref <<- data.frame(selected = as.integer(seq_len(n) %in% index), blaze = B2/u)
}), print = FALSE)
q <- if (length(args) >= 5) as.numeric(args[5]) else 0.95
d <- if (length(args) >= 6) as.numeric(args[6]) else 0.25
flux <- ALSFS(x, lab, q=q, d=d)
write.csv(cbind(ref, flux), args[2], row.names = FALSE)
