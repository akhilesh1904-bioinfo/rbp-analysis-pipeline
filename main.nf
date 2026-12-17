#!/usr/bin/env nextflow
/*
 * rbp-pipeline: run many datasets (one config per protein / cell line) in parallel, test trained
 * models on other datasets, and compare everything in one report.
 *
 *   nextflow run akhilesh1904-bioinfo/rbp-analysis-pipeline --runs runs.csv [--evaluate evaluate.csv]
 *   nextflow run akhilesh1904-bioinfo/rbp-analysis-pipeline -profile test        # synthetic demo
 *
 * runs.csv      one column `config`: rbp-pipeline YAML configs (paths relative to the CSV)
 * evaluate.csv  columns `config,model`: test the models of run `model` (its `name`) on dataset `config`
 *
 * Each run is an ordinary `rbp-pipeline run`; add -resume to skip runs that already finished.
 */
nextflow.enable.dsl = 2

def configName(f) {
    // fully qualified: Groovy `import` declarations are rejected by the strict Nextflow syntax
    def data = new org.yaml.snakeyaml.Yaml().load(file(f).text)
    if (!data || !data.name) error "Config ${f} has no `name`"
    return data.name as String
}

def readSheet(String sheet, List required) {
    def csv = file(sheet, checkIfExists: true)
    def rows = csv.splitCsv(header: true)
    rows.each { r ->
        required.each { k -> if (!r[k]) error "${sheet}: every row needs a `${k}` column value (got ${r})" }
    }
    return rows.collect { r -> r + [config: csv.parent.resolve(r.config as String).toString()] }
}

def setArgs() {
    params.set ? params.set.toString().tokenize(',').collect { s -> "--set ${s.trim()}" }.join(' ') : ''
}

process DEMO {
    tag 'demo'
    output:
    path 'demo', emit: dir

    script:
    """
    rbp-pipeline demo --out demo
    """
}

process RUN {
    tag "${name}"
    publishDir params.outdir, mode: 'copy', saveAs: { fn -> fn.replaceFirst(/^out\//, '') }
    cpus { Math.min(params.cpus as int, Runtime.runtime.availableProcessors()) }

    input:
    tuple val(name), path(config)

    output:
    tuple val(name), path("out/${name}"), emit: run

    script:
    """
    export RBP_PIPELINE_CACHE='${params.cache_dir}'
    export OMP_NUM_THREADS=${task.cpus} MKL_NUM_THREADS=${task.cpus}
    rbp-pipeline run ${config} --set output_dir=out ${setArgs()}
    """
}

process EVALUATE {
    tag "${name} with ${model}"
    publishDir params.outdir, mode: 'copy', saveAs: { fn -> fn.replaceFirst(/^out\//, '') }
    cpus { Math.min(params.cpus as int, Runtime.runtime.availableProcessors()) }

    input:
    tuple val(model), path(model_dir, stageAs: 'model/*'), val(name), path(config)

    output:
    tuple val(name), path("out/${name}"), emit: run

    script:
    """
    export RBP_PIPELINE_CACHE='${params.cache_dir}'
    export OMP_NUM_THREADS=${task.cpus} MKL_NUM_THREADS=${task.cpus}
    rbp-pipeline evaluate ${config} --model ${model_dir} --set output_dir=out ${setArgs()}
    """
}

process COMPARE {
    tag "${dirs.size()} datasets"
    publishDir params.outdir, mode: 'copy'

    input:
    path dirs, stageAs: 'runs/*'

    output:
    path 'compare'

    script:
    """
    rbp-pipeline compare ${dirs.join(' ')} --out compare
    """
}

workflow {
    if (!params.demo && !params.runs) {
        error "Give --runs runs.csv (column `config`), or -profile test for the synthetic demo"
    }

    if (params.demo) {
        DEMO()
        runs_in = DEMO.out.dir.flatMap { d ->
            d.resolve('runs.csv').splitCsv(header: true).collect { r -> d.resolve(r.config as String) }
        }.map { f -> tuple(configName(f), f) }
        evals_in = params.evaluate == false ? channel.empty() : DEMO.out.dir.flatMap { d ->
            d.resolve('evaluate.csv').splitCsv(header: true).collect { r -> tuple(r.model as String, d.resolve(r.config as String)) }
        }.map { m, f -> tuple(m, configName(f), f) }
    } else {
        def runs = readSheet(params.runs, ['config'])
        def names = runs.collect { r -> configName(r.config) }
        def dupes = names.countBy { n -> n }.findAll { _n, count -> count > 1 }.keySet()
        if (dupes) error "Configs share a name: ${dupes}. Every dataset needs its own `name`."
        def evals = params.evaluate ? readSheet(params.evaluate, ['config', 'model']) : []
        evals.each { e ->
            if (!names.contains(e.model)) error "evaluate.csv: model '${e.model}' is not the name of any config in ${params.runs} (${names})"
        }
        def evalNames = evals.collect { e -> configName(e.config) }
        def clash = evalNames.findAll { n -> names.contains(n) || evalNames.count(n) > 1 }
        if (clash) error "Evaluation configs need names different from the runs and from each other: ${clash.unique()}"
        log.info "rbp-pipeline: ${runs.size()} run(s), ${evals.size()} evaluation(s) -> ${params.outdir}"
        runs_in = channel.fromList(runs.collect { r -> tuple(configName(r.config), file(r.config, checkIfExists: true)) })
        evals_in = channel.fromList(evals.collect { e -> tuple(e.model as String, configName(e.config), file(e.config, checkIfExists: true)) })
    }

    // where the results will land (reported up front: `workflow.onComplete` is not valid strict syntax)
    log.info "Per-dataset reports: ${params.outdir}/<name>/<name>_report.html" +
             (params.compare ? "\nComparison: ${params.outdir}/compare/compare_report.html" : "")

    RUN(runs_in)
    // pair each evaluation with the finished run whose models it tests
    to_eval = RUN.out.run.cross(evals_in) { row -> row[0] }.map { run, ev -> tuple(run[0], run[1], ev[1], ev[2]) }
    EVALUATE(to_eval)

    if (params.compare) {
        COMPARE(RUN.out.run.mix(EVALUATE.out.run).map { row -> row[1] }.collect())
    }
}
