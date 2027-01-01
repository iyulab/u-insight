// Binding behaviour gate: errors and absent values as a JS caller sees them.
//
// An import-only smoke test proves the package loads, not that any binding
// answers with the documented shape. The host-target tests never build a JS
// `Error` and serialize with serde_json, so what is only observable against
// the built package is whether a refusal arrives as an `Error` carrying
// `code` and its fields, and an absent value as `null` rather than
// `undefined` or `NaN`.
//
//   PKG_NAME=<package-name> node scripts/npm-behaviour-gate.mjs
//
// Run it from a directory where the package is installed -- the publish
// workflow's smoke directory, or any directory with a local build under
// node_modules. The package is resolved from the working directory, not from
// this file. The publish workflow runs it after the README examples and before
// `npm publish`; keeping the assertions in a file rather than in the workflow
// means the same checks can run against a local build before the push that
// publishes, so an assertion the engine no longer satisfies is found there.

import { createRequire } from 'node:module'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

const pkg = process.env.PKG_NAME
if (!pkg) {
  console.error('usage: PKG_NAME=<package-name> node npm-behaviour-gate.mjs')
  process.exit(2)
}
const requireFromCwd = createRequire(join(process.cwd(), 'noop.js'))
const m = await import(pathToFileURL(requireFromCwd.resolve(pkg)).href)
let checks = 0
const ok = (c, msg) => { checks++; if (!c) throw new Error(msg) }
const refusal = (f) => { try { f() } catch (e) { return e } return null }


const isRefusal = (e, code) => e instanceof Error && e.code === code && typeof e.message === 'string' && e.message.length > 0
const show = (e) => `${JSON.stringify(e)} ${e}`

// An absent statistic is `undefined`, never a number.
let cols = m.describe({ a: [1, 2, 3, 4, 5], one: [7, null, null, null, null], gaps: [1, null, NaN, 3, null], none: [null, null, null, null, null] })
const col = (name) => cols.find((c) => c.name === name).numeric
ok(col('a').count === 5 && col('a').null_count === 0 && col('a').mean === 3 && col('a').median === 3 && col('a').variance === 2.5,
  `describe: a full column: ${JSON.stringify(col('a'))}`)
ok(col('one').mean === 7 && col('one').std_dev === undefined && col('one').variance === undefined &&
  col('one').skewness === undefined && col('one').kurtosis === undefined,
  `describe: one value has no spread: ${JSON.stringify(col('one'))}`)
ok(col('gaps').null_count === 3 && col('gaps').mean === 2 && col('gaps').skewness === undefined,
  `describe: null and NaN are both missing: ${JSON.stringify(col('gaps'))}`)
ok(col('none').null_count === 5 && col('none').mean === undefined && col('none').min === undefined && col('none').median === undefined,
  `describe: a column with no valid values: ${JSON.stringify(col('none'))}`)
const flat = m.describe({ c: [2, 2, 2, 2] })[0].numeric
ok(flat.std_dev === 0 && flat.skewness === undefined && flat.kurtosis === undefined,
  `describe: a constant column has no skewness or kurtosis: ${JSON.stringify(flat)}`)
let e = refusal(() => m.describe({ a: [1, 2], b: [1, Infinity] }))
ok(isRefusal(e, 'value_not_finite') && e.parameter === 'data.b' && e.index === 1, `describe: Infinity: ${show(e)}`)

// correlation_matrix
const corr = m.correlation_matrix({ x: [1, 2, 3, 4], y: [2, 4, 6, 8.5] })
ok(corr.names.join() === 'x,y' && corr.matrix.length === 4 && corr.matrix[0] === 1 && corr.matrix[3] === 1 &&
  corr.matrix[1] > 0.99 && corr.matrix[1] === corr.matrix[2], `correlation_matrix: ${JSON.stringify(corr)}`)
ok(m.correlation_matrix({ x: [1, 2, 3] }).matrix.join() === '1', 'correlation_matrix: one column is the 1 x 1 matrix [1]')
e = refusal(() => m.correlation_matrix({ x: [1, 2], y: [2, 1] }))
ok(isRefusal(e, 'insufficient_data') && e.min === 3 && e.got === 2, `correlation_matrix: two rows: ${show(e)}`)
e = refusal(() => m.correlation_matrix({ x: [1, 2, 3], y: [5, 5, 5] }))
ok(isRefusal(e, 'degenerate_data') && e.parameter === 'data.y', `correlation_matrix: a constant column: ${show(e)}`)
e = refusal(() => m.correlation_matrix({ x: [1, 2, 3], y: [1, 2, 4], _method: 'kendal' }))
ok(isRefusal(e, 'unknown_option') && e.parameter === '_method' && e.got === 'kendal' && Array.isArray(e.expected),
  `correlation_matrix: an unknown method: ${show(e)}`)

// Clustering: results, and the refusals a caller can act on.
const points = [[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10]]
const km = m.kmeans(points, 2)
ok(km.labels.length === 6 && km.labels[0] === km.labels[1] && km.labels[1] === km.labels[2] &&
  km.labels[3] === km.labels[4] && km.labels[4] === km.labels[5] && km.labels[0] !== km.labels[3],
  `kmeans: two separated groups: ${JSON.stringify(km)}`)
e = refusal(() => m.kmeans([], 2))
ok(isRefusal(e, 'empty_input'), `kmeans: no points: ${show(e)}`)
e = refusal(() => m.kmeans(points, 2.5))
ok(isRefusal(e, 'malformed_input') && e.parameter === 'k', `kmeans: k 2.5: ${show(e)}`)
e = refusal(() => m.kmeans(points, -1))
ok(isRefusal(e, 'parameter_out_of_range') && e.parameter === 'k' && e.got === -1, `kmeans: k -1: ${show(e)}`)
e = refusal(() => m.kmeans(points, 7))
ok(isRefusal(e, 'insufficient_data') && e.min === 7 && e.got === 6, `kmeans: more clusters than points: ${show(e)}`)
e = refusal(() => m.kmeans([[0, 0], [1], [2, 2]], 2))
ok(isRefusal(e, 'dimension_mismatch') && e.index === 1 && e.expected === 2 && e.got === 1, `kmeans: a short row: ${show(e)}`)
e = refusal(() => m.kmeans([[0, 0], [1, NaN], [2, 2]], 2))
ok(isRefusal(e, 'value_not_finite'), `kmeans: NaN: ${show(e)}`)
e = refusal(() => m.kmeans([[0, 0], [1, null], [2, 2]], 2))
ok(isRefusal(e, 'malformed_input'), `kmeans: null is not read as 0: ${show(e)}`)
e = refusal(() => m.kmeans(JSON.stringify(points), 2))
ok(isRefusal(e, 'malformed_input'), `kmeans: a JSON string: ${show(e)}`)
e = refusal(() => m.kmeans([0, 1, 2, 3], 2))
ok(isRefusal(e, 'malformed_input'), `kmeans: a flat array where a matrix belongs: ${show(e)}`)

e = refusal(() => m.hierarchical(points, ['ward']))
ok(isRefusal(e, 'malformed_input'), `hierarchical: an array as the options: ${show(e)}`)

const hc = m.hierarchical(points, { linkage: 'ward', n_clusters: 2 })
ok(hc.labels.length === 6 && hc.labels[0] === hc.labels[2] && hc.labels[3] === hc.labels[5] && hc.labels[0] !== hc.labels[3],
  `hierarchical: two separated groups: ${JSON.stringify(hc)}`)
e = refusal(() => m.hierarchical(points, { linkage: 'centroid', n_clusters: 2 }))
ok(isRefusal(e, 'unknown_option') && e.parameter === 'linkage' && e.got === 'centroid' &&
  e.expected.join() === 'single,complete,average,ward', `hierarchical: an unknown linkage: ${show(e)}`)
e = refusal(() => m.hierarchical(points, { linkage: 'ward' }))
ok(isRefusal(e, 'missing_option') && Array.isArray(e.expected), `hierarchical: neither stopping rule: ${show(e)}`)
e = refusal(() => m.hierarchical(points, { linkage: 'ward', n_clusters: 2, distance_threshold: 1 }))
ok(isRefusal(e, 'invalid_option') && e.parameter === 'distance_threshold', `hierarchical: both stopping rules: ${show(e)}`)
e = refusal(() => m.hierarchical(points, { linkage: 'ward', n_clusters: 2, no_such_option: 1 }))
ok(isRefusal(e, 'malformed_input'), `hierarchical: an unknown key: ${show(e)}`)
// The same place has the same name whichever reason refuses it.
for (const [value, code] of [[NaN, 'value_not_finite'], [null, 'malformed_input']]) {
  e = refusal(() => m.dbscan(points, { epsilon: value, min_samples: 2 }))
  ok(isRefusal(e, code) && e.parameter === 'epsilon', `dbscan: epsilon ${value}: ${show(e)}`)
}
for (const [value, code] of [[NaN, 'value_not_finite'], ['x', 'malformed_input']]) {
  e = refusal(() => m.correlation_matrix({ a: [1, 2, 3], b: [1, value, 2] }))
  ok(isRefusal(e, code) && e.parameter === 'data.b' && e.index === 1, `correlation_matrix: b[1] ${value}: ${show(e)}`)
}

e = refusal(() => m.dbscan([], { epsilon: 1, min_samples: 2 }))
ok(isRefusal(e, 'empty_input'), `dbscan: no points: ${show(e)}`)
e = refusal(() => m.silhouette(points, [0, 0, 0, 1, 1], 2))
ok(isRefusal(e, 'dimension_mismatch') && e.expected === 6 && e.got === 5, `silhouette: labels shorter than the data: ${show(e)}`)

// Mostly equal values: the scale is named, and equal ones are refused, not "0 outliers".
const counts = Array(30).fill(0)
counts[3] = 500
counts[9] = 1
for (const method of ['iqr', 'modified_zscore', 'hampel']) {
  const r = m.detect_univariate_outliers({ data: counts, method })
  ok(r.scale === 'mean_abs_dev' && r.indices.join() === '3' && r.scores[0] > 5 && r.scores[0] < 50 && r.upper_fence > 1,
    `detect_univariate_outliers: ${method} on counts: ${JSON.stringify(r)}`)
}
ok(m.detect_univariate_outliers({ data: [1, 2, 3, 4, 50] }).scale === 'iqr', 'detect_univariate_outliers: the IQR is named')
e = refusal(() => m.detect_univariate_outliers({ data: [5, 5, 5, 5] }))
ok(isRefusal(e, 'degenerate_data') && e.parameter === 'data', `detect_univariate_outliers: equal values: ${show(e)}`)
e = refusal(() => m.detect_univariate_outliers({ data: [1, 2] }))
ok(isRefusal(e, 'insufficient_data') && e.parameter === 'data' && e.min === 3 && e.got === 2, `detect_univariate_outliers: two values: ${show(e)}`)

// A mask per point, not a list of indices.
const forest = m.isolation_forest([...points, [100, 100]], { seed: 1 })
ok(forest.scores.length === 7 && forest.anomalies.length === 7 && forest.anomalies.every((a) => typeof a === 'boolean') &&
  typeof forest.threshold === 'number' && forest.anomaly_count === forest.anomalies.filter(Boolean).length,
  `isolation_forest: ${JSON.stringify(forest)}`)

// The catalogue lists every code a refusal above carried.
const catalogue = m.codes()
const listed = new Set(catalogue.refusals.map((r) => r.code))
for (const code of ['unknown_option', 'missing_option', 'invalid_option', 'parameter_out_of_range', 'insufficient_data',
  'value_not_finite', 'dimension_mismatch', 'empty_input', 'degenerate_data', 'malformed_input', 'internal']) {
  ok(listed.has(code), `codes() lists ${code}`)
}
ok(catalogue.refusals.every((r) => Array.isArray(r.fields)) && Array.isArray(catalogue.violations) && catalogue.violations.length === 0,
  `codes() shape: ${JSON.stringify(catalogue)}`)

console.log(`behaviour gate: ok (${checks} checks)`)
