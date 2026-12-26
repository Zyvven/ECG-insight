import type { DataMode } from '../types'

interface FooterProps {
  dataMode: DataMode
}

export function Footer({ dataMode }: FooterProps) {
  return (
    <footer className="row between">
      <span>
        {dataMode === 'real'
          ? '仅供课程演示 · 真实记录与模型推理仅在本机运行'
          : '仅供课程演示 · 全部波形和分数均为模拟数据'}
      </span>
      <span>ECG INSIGHT</span>
    </footer>
  )
}
