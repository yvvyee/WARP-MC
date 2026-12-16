/* yvvyee: DCTIF 대비 최소제곱 오라클 보간 필터 통계 (stage 2 gate, 측정 전용) */
#pragma once

#include "CommonLib/Picture.h"
#include <vector>
#include <string>

class InterPrediction;

class InterpOracle
{
public:
  static InterpOracle &get();
  bool enabled() const { return m_enabled; }
  void processPicture(Picture &pic, InterPrediction *interPred);
  void finalize();
  // 누적 통계 저장/병합 평가 (VTM_ORACLE_EVAL=out.txt, 인자=*.bin)
  void dump(const std::string &path) const;
  bool load(const std::string &path);
  int evalFiles(int argc, char **argv);

  static const int R = 2;                // post-filter radius (5x5)
  static const int T = (2 * R + 1) * (2 * R + 1);
  static const int NPH = 16;             // quarter-pel 2D phase classes

  struct LS
  {
    int dim = 0;
    std::vector<double> A, b;
    double tt = 0, n = 0;
    void init(int d) { dim = d; A.assign(d * d, 0); b.assign(d, 0); tt = 0; n = 0; }
    void add(const double *x, const int *idx, int nnz, double t);
    void merge(const LS &o);
  };

private:
  InterpOracle();
  ~InterpOracle();
  bool m_enabled = false;
  std::string m_out;
  double m_lamRel = 1e-5, m_minPer = 20.0;
  int m_foldShift = 7;
  // strata: 0 uni, 1 bi without BDOF, 2 bi with BDOF
  static const int NS = 3;
  // [fold][stratum]
  LS m_common[2][NS];          // 25-dim on averaged DCTIF patch (A, B)
  LS m_phase[2][NS];           // uni: 16x25 slots (one slot active); bi: 16x25 joint (per-hypothesis own-phase filter)
  std::vector<LS> m_pair[2][NS]; // bi: 256 pair classes, 50-dim; uni: 16 classes, 25-dim
  double m_slotN[2][NS][NPH] = { { { 0 } } }; // phase 모형 슬롯별 표본 수
  double m_sseVtm[NS] = { 0 }, m_sseOwn[NS] = { 0 }, m_cnt[NS] = { 0 };
  double m_excl[8] = { 0 };    // 0 intra/ibc 1 ciip 2 geo 3 affine 4 bcw 5 wp 6 dmvr-applied(info) 7 altHpel(info)
  double m_pairHist[NS][256] = { { 0 } };
  double m_dphHist[NS][2][16] = { { { 0 } } };
  int m_numPics = 0;
};
