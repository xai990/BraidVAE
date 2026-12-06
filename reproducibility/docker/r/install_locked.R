lock <- read.csv('/build/sources.lock.csv', stringsAsFactors=FALSE)
lib <- '/usr/local/lib/R/site-library'
dir.create(lib, recursive=TRUE, showWarnings=FALSE)
.libPaths(c(lib, .libPaths()))
done <- character()
while (length(done) < nrow(lock)) {
  progress <- FALSE
  for (i in seq_len(nrow(lock))) {
    p <- lock$Package[i]
    if (p %in% done) next
    deps <- strsplit(lock$dependencies[i], ';', fixed=TRUE)[[1]]
    if (!all(deps %in% done)) next
    message('INSTALL LOCKED: ', p, ' ', lock$Version[i])
    install.packages(file.path('/build/sources', lock$filename[i]), repos=NULL,
                     type='source', lib=lib, Ncpus=1)
    actual <- packageDescription(p, lib.loc=lib)$Version
    stopifnot(identical(actual, lock$Version[i]))
    done <- c(done, p)
    progress <- TRUE
  }
  if (!progress) stop('Unresolved dependencies: ', paste(setdiff(lock$Package,done), collapse=', '))
}
write.csv(installed.packages()[,c('Package','Version','Built')],
          '/opt/braid/r-installed-packages.csv', row.names=FALSE)
writeLines(capture.output(sessionInfo()), '/opt/braid/r-build-session.txt')
