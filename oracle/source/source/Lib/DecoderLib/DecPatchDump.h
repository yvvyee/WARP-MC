/* yvvyee: 비선형 오라클 측정용 4x4 블록 패치 덤프 (stage 2b, 측정 전용) */
#pragma once

#include "CommonLib/Picture.h"
#include <cstdio>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

class InterPrediction;

class DecPatchDump
{
public:
  static DecPatchDump &get();
  bool enabled() const { return m_fp != nullptr; }
  void processPicture(Picture &pic, InterPrediction *interPred);

  static const int RW  = 4;                 // window radius
  static const int WS  = 4 + 2 * RW;        // 12
  static const int REC = 10 + 2 * WS * WS + 16 + 16;  // int16 per record
  static const int IW  = 20;                             // 정수 참조 창 (VTM_DUMP_INTWIN)
  static const int HX  = 6;
  // yvvyee: 타일 레코드 (VTM_DUMP_TILE): 머리부 32 + 가설별 32x32 창 2 + 가설별 32x32 지도 2 + 원본 16x16 + VTM 예측 16x16 (stage4 11.5절)
  static const int TW = 32, TT = 16, RECT = 32 + 2 * TW * TW + 2 * TW * TW + 2 * TT * TT;                              // 확장 머리부 (VTM_DUMP_CODEMAP): imv, merge, go1, dPoc0, dPoc1, ((w/4)<<8|(h/4))

  // yvvyee: 참조 화면 부호화 구조 지도 (4x4 단위, 15비트)
  //   [0] TU 좌측 경계  [1] TU 상단 경계  [2-3] 좌측 경계 bS  [4-5] 상단 경계 bS
  //   [6] 휘도 cbf      [7] 인트라        [8-13] CU QP(0..63) [14] 유효
  struct PicMap
  {
    int w4 = 0, h4 = 0;
    std::vector<uint16_t> u;
  };
  void noteBS(int poc, int edgeDir, int x, int y, int bs);   // LoopFilter 훅 (복호 중 bS 수집)

private:
  DecPatchDump();
  ~DecPatchDump();
  void buildMap(Picture &pic);
  FILE       *m_fp   = nullptr;
  FILE       *m_orig = nullptr;
  int         m_inBd = 8;
  int         m_rate = 16;
  bool        m_intWin = false;
  bool        m_codeMap = false;
  bool        m_tile = false;
  long long   m_nRec = 0;
  std::vector<int16_t> m_origY;
  std::map<int, PicMap> m_maps;                          // POC -> 지도
  std::map<int, std::vector<uint32_t>> m_bs[2];          // POC -> (y4<<13 | x4<<2 | bS) 목록 (EDGE_VER, EDGE_HOR)
  std::map<int, long long> m_hookCalls;                  // 진단용 훅 호출 수
};
