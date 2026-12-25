import assert from 'node:assert/strict'
import test from 'node:test'
import {
  LEADS,
  SAMPLE_COUNT,
  buildWavePath,
  buildWavePathFromValues,
  clampWindowStart,
  displayScaleForSignals,
  resolveWaveformWindow,
  waveformSegment,
  waveformValues,
} from '../src/lib/ecg.ts'

const WINDOWS = [
  { label: '0–10 秒', from: 0, duration: 10, count: 1000, first: 0, last: 999 },
  { label: '6–10 秒', from: 6, duration: 4, count: 400, first: 600, last: 999 },
  { label: '8–10 秒', from: 8, duration: 2, count: 200, first: 800, last: 999 },
  { label: '1.8–5.8 秒', from: 1.8, duration: 4, count: 400, first: 180, last: 579 },
]

test('每条导联生成恰好 1000 个有限值', () => {
  for (let recordIndex = 0; recordIndex < 4; recordIndex += 1) {
    for (let leadIndex = 0; leadIndex < LEADS.length; leadIndex += 1) {
      const values = waveformValues(recordIndex, leadIndex)
      assert.equal(values.length, SAMPLE_COUNT)
      assert.ok(values.every(Number.isFinite))
    }
  }
})

test('窗口按左闭右开取点，点数和首末索引正确', () => {
  for (const window of WINDOWS) {
    const resolved = resolveWaveformWindow(window.from, window.duration)
    assert.equal(resolved.pointCount, window.count, window.label)
    assert.equal(resolved.startIndex, window.first, window.label)
    assert.equal(resolved.lastIndex, window.last, window.label)
    assert.equal(resolved.endIndex - resolved.startIndex, window.count, window.label)

    const segment = waveformSegment(0, 1, window.from, window.duration)
    assert.equal(segment.values.length, window.count, window.label)
    assert.ok(segment.values.every(Number.isFinite), window.label)
    assert.equal(segment.startIndex, window.first, window.label)
    assert.equal(segment.lastIndex, window.last, window.label)
  }
})

test('超出有效范围的窗口只保留实际存在的点', () => {
  const clipped = resolveWaveformWindow(9, 4)
  assert.equal(clipped.startIndex, 900)
  assert.equal(clipped.pointCount, 100)
  assert.equal(clipped.lastIndex, 999)
})

test('概览、主图和缩略图共用同一数组', () => {
  const source = waveformValues(0, 1)
  assert.equal(waveformValues(0, 1), source)
  assert.equal(waveformSegment(0, 1, 1.8, 4).values[0], source[180])
  assert.equal(waveformSegment(0, 1, 0, 10).values[999], source[999])

  const thumbnail = waveformSegment(0, 1, 2.2, 1.74)
  assert.equal(thumbnail.startIndex, 220)
  assert.equal(thumbnail.pointCount, 174)
  assert.equal(thumbnail.lastIndex, 393)
})

test('路径点数正确，首点贴左边缘、末点贴右边缘', () => {
  for (const window of WINDOWS) {
    const path = buildWavePath(0, 1, window.from, window.duration, 42)
    const segments = path.split('L')
    assert.equal(segments.length, window.count, window.label)
    assert.ok(segments[0].startsWith('M0.00 '), window.label)
    assert.ok(segments[segments.length - 1].startsWith('1000.00 '), window.label)
  }
})

test('10 秒全览与窗口起点边界', () => {
  assert.equal(clampWindowStart(3, 10), 0)
  assert.equal(clampWindowStart(7, 4), 6)
  assert.equal(clampWindowStart(-1, 2), 0)
  assert.equal(clampWindowStart(5.86, 4), 5.9)
})

test('真实数组路径按同一窗口规则生成 200/400/1000 点', () => {
  const values = Array.from(
    { length: SAMPLE_COUNT },
    (_, index) => (index - 500) / 250,
  )
  for (const window of WINDOWS) {
    const path = buildWavePathFromValues(
      values,
      window.from,
      window.duration,
      20,
    )
    const segments = path.split('L')
    assert.equal(segments.length, window.count, window.label)
    assert.ok(segments[0].startsWith('M0.00 '), window.label)
    assert.ok(segments[segments.length - 1].startsWith('1000.00 '), window.label)
  }
  assert.equal(buildWavePathFromValues([], 0, 4, 20), '')
})

test('统一显示缩放按记录最大绝对值计算', () => {
  assert.equal(displayScaleForSignals([[0, 1, -2], [0.5, 0, -0.25]]), 20)
  assert.equal(displayScaleForSignals([[0, 0.5, -0.25]]), 42)
  assert.equal(displayScaleForSignals([[0, 0, 0]]), 42)
  assert.equal(displayScaleForSignals([[0, Number.NaN, 1]]), 40)
})
