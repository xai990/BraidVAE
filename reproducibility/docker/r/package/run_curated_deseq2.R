#!/usr/bin/env Rscript
# Five DESeq2 contrasts from raw expected counts, with explicit barcode curation.
# The supplied BRAID lists are fixed annotations, NOT a filter on model fitting.
# Run: Rscript run_curated_deseq2.R [new_output_directory]

script_arg <- grep('^--file=', commandArgs(), value=TRUE)
package_dir <- if(length(script_arg)) dirname(normalizePath(sub('^--file=', '', script_arg[1]))) else getwd()
config <- list(
  count_directory = Sys.getenv('BRAID_COUNT_DIRECTORY', file.path(package_dir, 'inputs', 'raw_counts')),
  sample_metadata = file.path(package_dir, 'inputs', 'model_samples_1138.tsv'),
  gene_list = file.path(package_dir, 'inputs', 'Gene_Lists_PatientIG_OriginalScoring_Mean_Plus_2SD.csv'),
  R_library = Sys.getenv('BRAID_R_LIBRARY', '')
)

main <- function() {
  args <- commandArgs(trailingOnly=TRUE)
  if (length(args)>1L) stop('Supply at most one argument: a new output directory.')
  script_arg <- grep('^--file=',commandArgs(),value=TRUE)
  script_dir <- if(length(script_arg)) dirname(normalizePath(sub('^--file=','',script_arg[1]))) else getwd()
  out <- if(length(args)) args[1] else file.path(script_dir,'results_1123')
  if(dir.exists(out) && length(list.files(out,all.files=TRUE,no..=TRUE)))
    stop('Output directory is not empty. Choose a new directory to preserve prior results.')
  dir.create(out,recursive=TRUE,showWarnings=FALSE)
  out <- normalizePath(out)
  if(nzchar(config$R_library) && dir.exists(config$R_library)) .libPaths(c(config$R_library,.libPaths()))
  for(pkg in c('DESeq2','digest','jsonlite'))
    if(!requireNamespace(pkg,quietly=TRUE)) stop('Required R package not installed: ',pkg)
  suppressPackageStartupMessages(library(DESeq2))
  if(as.character(packageVersion('DESeq2'))!='1.42.1')
    stop('This verified setup uses DESeq2 1.42.1. Use its recorded environment for a matched rerun.')
  options(stringsAsFactors=FALSE,digits=17)
  set.seed(42)
  BiocParallel::register(BiocParallel::SerialParam())

  stages <- c('normal_GTEX','normal_TCGA','Stage_I','Stage_II','Stage_III')
  group_names <- c('GTEx normal','TCGA normal','Stage I','Stage II','Stage III')
  names(group_names) <- stages
  pairs <- list(stages[c(1,2)],stages[c(1,3)],stages[c(2,3)],stages[c(3,4)],stages[c(4,5)])
  files <- file.path(config$count_directory,c('brcarsemcounttcga.txt','brcarsemcounttcgat.txt','breastrsemcountgtex.txt'))
  inputs <- c(files,config$sample_metadata,config$gene_list)
  stopifnot(all(file.exists(inputs)))
  hash_inputs <- function() data.frame(path=inputs,sha256=vapply(inputs,function(p)digest::digest(file=p,algo='sha256'),character(1)))
  initial_hashes <- hash_inputs()
  write.csv(initial_hashes,file.path(out,'input_sha256.csv'),row.names=FALSE)
  capture.output(sessionInfo(),file=file.path(out,'sessionInfo.txt'))
  write_csv <- function(x,name) write.csv(x,file.path(out,name),row.names=FALSE,na='NA')

  cat('Reading raw count files with duplicate headers preserved.\n')
  count_tables <- list(); locations <- list(); annotation <- NULL
  for(i in seq_along(files)) {
    # check.names=FALSE is essential: do not silently convert duplicate sample
    # names to .1/.2 and then match them to unrelated -1/-2 model aliases.
    d <- read.delim(files[i],header=TRUE,check.names=FALSE,quote='',comment.char='',row.names=NULL)
    stopifnot(identical(names(d)[1:2],c('Hugo_Symbol','Entrez_Gene_Id')))
    a <- d[,1:2]; names(a) <- c('gene','entrez')
    stopifnot(!anyNA(a$gene),!anyDuplicated(a$gene))
    if(is.null(annotation)) annotation <- a else stopifnot(identical(annotation,a))
    counts <- as.matrix(d[,-c(1,2),drop=FALSE])
    stopifnot(is.numeric(counts),all(is.finite(counts)),all(counts>=0))
    count_tables[[i]] <- counts
    locations[[i]] <- data.frame(barcode=names(d)[-(1:2)],file_index=i,source_file=files[i],
                                count_column=seq_len(ncol(counts)),raw_column_1based=seq_len(ncol(counts))+2L)
  }
  locations <- do.call(rbind,locations)
  stopifnot(nrow(annotation)==20242L)
  loc_by_barcode <- split(seq_len(nrow(locations)),locations$barcode)
  get_vector <- function(loc) count_tables[[locations$file_index[loc]]][,locations$count_column[loc]]
  duplicate_rows <- list(); conflicting <- character()
  for(barcode in names(loc_by_barcode)) {
    pos <- loc_by_barcode[[barcode]]
    if(length(pos)==1L) next
    stopifnot(length(unique(locations$file_index[pos]))==1L)
    first <- get_vector(pos[1])
    equal <- vapply(pos,function(j)identical(first,get_vector(j)),logical(1))
    if(!all(equal)) conflicting <- c(conflicting,barcode)
    for(k in seq_along(pos)) {
      v <- get_vector(pos[k])
      duplicate_rows[[length(duplicate_rows)+1L]] <- data.frame(barcode=barcode,
        source_file=locations$source_file[pos[k]],raw_column_1based=locations$raw_column_1based[pos[k]],
        copy_ordinal=k,copies=length(pos),all_copies_identical=all(equal),equal_to_first=equal[k],
        differing_genes=sum(first!=v),max_abs_difference=max(abs(first-v)))
    }
  }

  meta <- read.delim(config$sample_metadata,check.names=FALSE,row.names=1)
  stopifnot(nrow(meta)==1138L,!anyDuplicated(rownames(meta)),all(meta$label %in% stages))
  stopifnot(identical(as.integer(table(factor(meta$label,levels=stages))),c(89L,110L,163L,557L,219L)))
  donor <- function(s) paste(head(strsplit(s,'-',fixed=TRUE)[[1]],if(startsWith(s,'TCGA-'))3L else 2L),collapse='-')
  maps <- vector('list',nrow(meta))
  for(i in seq_len(nrow(meta))) {
    sid <- rownames(meta)[i]; literal <- sid %in% names(loc_by_barcode)
    base <- if(literal) sid else sub('-[0-9]+$','',sid)
    if(!base %in% names(loc_by_barcode)) stop('Unresolved sample ID: ',sid)
    pos <- loc_by_barcode[[base]]
    if(!literal && (base==sid || length(pos)<2L)) stop('Alias cannot be justified by duplicate raw headers: ',sid)
    status <- if(base %in% conflicting) 'exclude_conflicting_count_columns' else if(!literal) 'collapse_identical_copy' else 'include'
    reason <- switch(status,
      exclude_conflicting_count_columns='Repeated literal barcode has different count vectors; exclude entire family',
      collapse_identical_copy='Identical repeated count columns; keep one unsuffixed representative',
      include='Unique barcode or one representative of identical count columns')
    maps[[i]] <- data.frame(original_sample_id=sid,sample_id=base,label=meta$label[i],
      donor_id=donor(base),source_file=locations$source_file[pos[1]],
      raw_columns_1based=paste(locations$raw_column_1based[pos],collapse=';'),
      copies=length(pos),original_id_matches_raw_header=literal,curation_status=status,reason=reason,
      # This selected location is used only for included records. For identical
      # copies, choosing the first does not change the numerical count vector.
      selected_location=if(status=='include')pos[1] else NA_integer_)
  }
  mapping <- do.call(rbind,maps)
  stopifnot(all(vapply(split(mapping$label,mapping$sample_id),function(x)length(unique(x))==1L,logical(1))))
  status_counts <- table(mapping$curation_status)
  stopifnot(status_counts[['include']]==1123L,
            status_counts[['exclude_conflicting_count_columns']]==13L,
            status_counts[['collapse_identical_copy']]==2L)
  stopifnot(length(intersect(conflicting,mapping$sample_id))==6L)
  manifest <- mapping[mapping$curation_status=='include',]
  stopifnot(!anyDuplicated(manifest$sample_id),length(unique(manifest$donor_id))==1017L)
  n_by_group <- table(factor(manifest$label,levels=stages))
  stopifnot(identical(as.integer(n_by_group),c(89L,109L,157L,549L,219L)))
  write_csv(mapping,'sample_crosswalk_all_1138.csv')
  write_csv(mapping[mapping$curation_status!='include',],'excluded_records_15.csv')
  write_csv(manifest,'sample_manifest_1123.csv')
  duplicates <- do.call(rbind,duplicate_rows)
  duplicates$in_model_cohort <- duplicates$barcode %in% mapping$sample_id
  write_csv(duplicates,'raw_duplicate_count_columns.csv')
  write_csv(data.frame(group=stages,samples=as.integer(n_by_group),donors=vapply(stages,function(s)length(unique(manifest$donor_id[manifest$label==s])),integer(1))),'cohort_counts.csv')
  count_matrix <- vapply(manifest$selected_location,get_vector,numeric(nrow(annotation)))
  rownames(count_matrix) <- annotation$gene; colnames(count_matrix) <- manifest$sample_id
  stopifnot(all(colSums(count_matrix)>0))
  rm(count_tables,d,counts); gc()

  gene_input <- read.csv(config$gene_list,check.names=FALSE,colClasses='character',
                         fileEncoding='UTF-8-BOM',na.strings='')
  expected_columns <- vapply(pairs,function(p)paste(group_names[p],collapse=' to '),character(1))
  stopifnot(identical(names(gene_input),expected_columns))
  fixed <- do.call(rbind,lapply(seq_along(pairs),function(k) {
    g <- gene_input[[k]]; g <- g[!is.na(g)&nzchar(g)]
    stopifnot(!anyDuplicated(g),all(trimws(g)==g),all(g %in% annotation$gene))
    data.frame(transition=paste(pairs[[k]],collapse='_to_'),gene=g)
  }))
  transitions <- vapply(pairs,paste,character(1),collapse='_to_')
  stopifnot(identical(as.integer(table(factor(fixed$transition,levels=transitions))),c(1048L,1028L,754L,506L,641L)))
  write_csv(fixed,'fixed_BRAID_gene_lists.csv')
  settings <- list(inputs=config,DESeq2_version=as.character(packageVersion('DESeq2')),
    sample_curation='Exclude all conflicting barcode families; retain one copy of identical count vectors',
    n_samples=nrow(manifest),n_donors=length(unique(manifest$donor_id)),
    prefilter='Unrounded expected count >=10 in at least min(n_source,n_target) samples, per contrast',
    count_preparation='round(expected_counts), integer storage; no FPKM/CPM/log transformation',
    design='~group; unpaired, group only; target versus source',
    size_factor_type='ratio',dispersion_fit='parametric',test='Wald',betaPrior=FALSE,
    minReplicatesForReplace=7L,independentFiltering=TRUE,alpha=0.05,pAdjustMethod='BH',
    LFC_shrinkage=FALSE,LFC_threshold=0,parallel=FALSE,seed=42L,
    BRAID_use='Fixed gene lists used only for annotation/overlap after fitting all eligible genes',
    scope='Matched full-cohort association analysis; does not adjust donor dependence or clinical/technical confounders; no BRAID retraining')
  jsonlite::write_json(settings,file.path(out,'analysis_settings.json'),pretty=TRUE,auto_unbox=TRUE)

  summaries <- list(); all_results <- list(); braid_results <- list()
  result_dir <- file.path(out,'contrasts'); dir.create(result_dir)
  for(k in seq_along(pairs)) {
    a <- pairs[[k]][1]; b <- pairs[[k]][2]; t <- transitions[k]
    cat('\nSTART',t,format(Sys.time()),'\n'); flush.console()
    m <- manifest[manifest$label %in% c(a,b),]
    rownames(m) <- m$sample_id; m$group <- factor(m$label,levels=c(a,b))
    unrounded <- count_matrix[,m$sample_id,drop=FALSE]
    nmin <- min(table(m$group))
    expressed <- rowSums(unrounded>=10); keep <- expressed>=nmin
    write.csv(data.frame(gene=annotation$gene,samples_expected_count_ge10=expressed,required_samples=nmin,retained=keep),file.path(result_dir,paste0(t,'_filter.csv')),row.names=FALSE)
    cts <- round(unrounded[keep,,drop=FALSE]); stopifnot(max(cts)<.Machine$integer.max)
    storage.mode(cts) <- 'integer'
    stopifnot(identical(colnames(cts),rownames(m)))
    dds <- DESeqDataSetFromMatrix(countData=cts,colData=m,design=~group)
    dds <- DESeq(dds,test='Wald',fitType='parametric',sfType='ratio',
                 betaPrior=FALSE,minReplicatesForReplace=7L,parallel=FALSE)
    res <- results(dds,contrast=c('group',b,a),alpha=0.05,independentFiltering=TRUE,
                   pAdjustMethod='BH',lfcThreshold=0,altHypothesis='greaterAbs')
    candidate <- fixed$gene[fixed$transition==t]
    d <- data.frame(gene=rownames(res),entrez=annotation$entrez[match(rownames(res),annotation$gene)],
                    as.data.frame(res),row.names=NULL)
    d$transition <- t; d$BRAID_original_candidate <- d$gene %in% candidate
    d$DEG <- !is.na(d$padj)&d$padj<0.05
    write.csv(d,file.path(result_dir,paste0(t,'.csv')),row.names=FALSE,na='NA')
    write.csv(data.frame(gene=rownames(dds),as.data.frame(mcols(dds))),file.path(result_dir,paste0(t,'_fit_diagnostics.csv')),row.names=FALSE,na='NA')
    write.csv(data.frame(sample_id=colnames(dds),group=colData(dds)$group,donor_id=m$donor_id,size_factor=sizeFactors(dds)),file.path(result_dir,paste0(t,'_samples.csv')),row.names=FALSE)
    saveRDS(list(results_metadata=metadata(res),dispersion_fit_attributes=attributes(dispersionFunction(dds)),results_names=resultsNames(dds)),file.path(result_dir,paste0(t,'_metadata.rds')))
    f <- d[match(candidate,d$gene),c('baseMean','log2FoldChange','lfcSE','stat','pvalue','padj')]
    f <- data.frame(transition=t,gene=candidate,tested=candidate %in% d$gene,f,row.names=NULL)
    f$status <- ifelse(!f$tested,'not_tested',ifelse(is.na(f$pvalue),'pvalue_unavailable',ifelse(is.na(f$padj),'padj_unavailable',ifelse(f$padj<0.05,'DEG','not_DEG'))))
    braid_results[[k]] <- f; all_results[[k]] <- d
    summaries[[k]] <- data.frame(transition=t,n_source=sum(m$label==a),n_target=sum(m$label==b),
      donors=length(unique(m$donor_id)),shared_donors_between_groups=length(intersect(m$donor_id[m$label==a],m$donor_id[m$label==b])),
      tested_genes=nrow(d),finite_pvalue=sum(is.finite(d$pvalue)),finite_padj=sum(is.finite(d$padj)),
      DEGs=sum(d$DEG),BRAID_set=length(candidate),BRAID_tested=sum(d$BRAID_original_candidate),
      BRAID_DEGs=sum(d$DEG&d$BRAID_original_candidate),
      beta_nonconverged=sum(!mcols(dds)$betaConv),genes_with_count_replacement=sum(mcols(dds)$replace))
    write_csv(do.call(rbind,summaries),'DESeq2_summary.csv')
    print(summaries[[k]]); cat('DONE',t,format(Sys.time()),'\n'); flush.console()
    rm(dds,cts,res,unrounded); gc()
  }
  write_csv(do.call(rbind,braid_results),'BRAID_gene_results.csv')
  con <- gzfile(file.path(out,'DESeq2_all_genes.csv.gz'),'wt')
  write.csv(do.call(rbind,all_results),con,row.names=FALSE,na='NA'); close(con)
  stopifnot(identical(initial_hashes,hash_inputs()))
  jsonlite::write_json(list(completed=TRUE,input_files_unchanged=TRUE,n_samples=nrow(manifest),
    n_contrasts=length(pairs),BRAID_gene_list_file_unchanged=TRUE),file.path(out,'completion_checks.json'),pretty=TRUE,auto_unbox=TRUE)
  cat('\nCompleted five contrasts. Results:',out,'\n')
}

main()
