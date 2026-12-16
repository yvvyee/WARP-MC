/* yvvyee: DCTIF 대비 최소제곱 오라클 보간 필터 통계 (stage 2 gate, 측정 전용)
 *
 * 부호화가 끝난 픽처마다 원본(true original), 복원 참조, 최종 움직임 장(DMVR 정제 반영)으로
 * DCTIF 출력 뒤에 붙는 5x5 선형 후필터의 정규방정식을 필터 집합별로 누적한다.
 *   common : 모든 화소 공통 (A: 전 층 공유, B: 층별)
 *   phase  : 가설마다 자기 1/4 위상 클래스의 필터 (C)
 *   pair   : 양방향 위상 쌍 클래스별 결합 필터 (D)
 * 검증은 CTU(128) 체커보드 2겹 교차검증. 환경변수 VTM_ORACLE_OUT 이 있을 때만 동작한다.
 */
#include "InterpOracle.h"
#include "CommonLib/InterPrediction.h"
#include "CommonLib/UnitTools.h"
#include "CommonLib/CodingStructure.h"
#include "CommonLib/Slice.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>

static const int LUMA_C[16][8] = {
  { 0, 0, 0, 64, 0, 0, 0, 0 },         { 0, 1, -3, 63, 4, -2, 1, 0 },     { -1, 2, -5, 62, 8, -3, 1, 0 },
  { -1, 3, -8, 60, 13, -4, 1, 0 },     { -1, 4, -10, 58, 17, -5, 1, 0 },  { -1, 4, -11, 52, 26, -8, 3, -1 },
  { -1, 3, -9, 47, 31, -10, 4, -1 },   { -1, 4, -11, 45, 34, -10, 4, -1 }, { -1, 4, -11, 40, 40, -11, 4, -1 },
  { -1, 4, -10, 34, 45, -11, 4, -1 },  { -1, 4, -10, 31, 47, -9, 3, -1 }, { -1, 3, -8, 26, 52, -11, 4, -1 },
  { 0, 1, -5, 17, 58, -10, 4, -1 },    { 0, 1, -4, 13, 60, -8, 3, -1 },   { 0, 1, -3, 8, 62, -5, 2, -1 },
  { 0, 1, -2, 4, 63, -3, 1, 0 } };
static const int ALT_HPEL[8] = { 0, 3, 9, 20, 20, 9, 3, 0 };

InterpOracle &InterpOracle::get()
{
  static InterpOracle inst;
  return inst;
}

InterpOracle::InterpOracle()
{
  const char *p = getenv("VTM_ORACLE_OUT");
  if (p && *p)
  {
    m_enabled = true;
    m_out     = p;
  }
  // 환경변수는 생성 시점에 읽어 둔다 (종료 시점 getenv 값이 보장되지 않음)
  if (const char *e = getenv("VTM_ORACLE_LAM")) m_lamRel = atof(e);
  if (const char *e = getenv("VTM_ORACLE_MINPER")) m_minPer = atof(e);
  if (const char *e = getenv("VTM_ORACLE_FOLDSHIFT")) m_foldShift = atoi(e);
  for (int f = 0; f < 2; f++)
  {
    for (int s = 0; s < NS; s++)
    {
      m_common[f][s].init(T);
      m_phase[f][s].init(NPH * T);
      if (s == 0)
      {
        m_pair[f][s].resize(NPH);
        for (auto &l: m_pair[f][s]) l.init(T);
      }
      else
      {
        m_pair[f][s].resize(NPH * NPH);
        for (auto &l: m_pair[f][s]) l.init(2 * T);
      }
    }
  }
}

InterpOracle::~InterpOracle()
{
  if (m_enabled && m_numPics > 0)
  {
    dump(m_out + ".bin");
    finalize();
  }
}

template<class F> static void forAll(F f, InterpOracle::LS (&c)[2][3], InterpOracle::LS (&p)[2][3], std::vector<InterpOracle::LS> (&q)[2][3])
{
  for (int a = 0; a < 2; a++)
    for (int s = 0; s < 3; s++)
    {
      f(c[a][s]); f(p[a][s]);
      for (auto &l: q[a][s]) f(l);
    }
}

void InterpOracle::dump(const std::string &path) const
{
  FILE *fp = fopen(path.c_str(), "wb");
  if (!fp) return;
  InterpOracle *me = const_cast<InterpOracle *>(this);
  fwrite(&m_numPics, sizeof(int), 1, fp);
  forAll([&](LS &l) { fwrite(l.A.data(), sizeof(double), l.A.size(), fp); fwrite(l.b.data(), sizeof(double), l.b.size(), fp); fwrite(&l.tt, sizeof(double), 1, fp); fwrite(&l.n, sizeof(double), 1, fp); },
         me->m_common, me->m_phase, me->m_pair);
  fwrite(m_slotN, sizeof(m_slotN), 1, fp);
  fwrite(m_sseVtm, sizeof(m_sseVtm), 1, fp); fwrite(m_sseOwn, sizeof(m_sseOwn), 1, fp); fwrite(m_cnt, sizeof(m_cnt), 1, fp);
  fwrite(m_excl, sizeof(m_excl), 1, fp); fwrite(m_pairHist, sizeof(m_pairHist), 1, fp); fwrite(m_dphHist, sizeof(m_dphHist), 1, fp);
  fclose(fp);
}

bool InterpOracle::load(const std::string &path)
{
  FILE *fp = fopen(path.c_str(), "rb");
  if (!fp) return false;
  InterpOracle tmp;  // 같은 형상의 빈 누적기
  int np = 0;
  bool ok = fread(&np, sizeof(int), 1, fp) == 1;
  forAll([&](LS &l) { ok = ok && fread(l.A.data(), sizeof(double), l.A.size(), fp) == l.A.size() && fread(l.b.data(), sizeof(double), l.b.size(), fp) == l.b.size()
                              && fread(&l.tt, sizeof(double), 1, fp) == 1 && fread(&l.n, sizeof(double), 1, fp) == 1; },
         tmp.m_common, tmp.m_phase, tmp.m_pair);
  ok = ok && fread(tmp.m_slotN, sizeof(m_slotN), 1, fp) == 1 && fread(tmp.m_sseVtm, sizeof(m_sseVtm), 1, fp) == 1 && fread(tmp.m_sseOwn, sizeof(m_sseOwn), 1, fp) == 1
       && fread(tmp.m_cnt, sizeof(m_cnt), 1, fp) == 1 && fread(tmp.m_excl, sizeof(m_excl), 1, fp) == 1 && fread(tmp.m_pairHist, sizeof(m_pairHist), 1, fp) == 1
       && fread(tmp.m_dphHist, sizeof(m_dphHist), 1, fp) == 1;
  fclose(fp);
  tmp.m_enabled = false;
  if (!ok) return false;
  m_numPics += np;
  for (int a = 0; a < 2; a++)
    for (int s = 0; s < NS; s++)
    {
      m_common[a][s].merge(tmp.m_common[a][s]); m_phase[a][s].merge(tmp.m_phase[a][s]);
      for (size_t q = 0; q < m_pair[a][s].size(); q++) m_pair[a][s][q].merge(tmp.m_pair[a][s][q]);
      for (int q = 0; q < NPH; q++) m_slotN[a][s][q] += tmp.m_slotN[a][s][q];
    }
  for (int s = 0; s < NS; s++)
  {
    m_sseVtm[s] += tmp.m_sseVtm[s]; m_sseOwn[s] += tmp.m_sseOwn[s]; m_cnt[s] += tmp.m_cnt[s];
    for (int q = 0; q < 256; q++) m_pairHist[s][q] += tmp.m_pairHist[s][q];
    for (int d = 0; d < 2; d++) for (int q = 0; q < 16; q++) m_dphHist[s][d][q] += tmp.m_dphHist[s][d][q];
  }
  for (int i = 0; i < 8; i++) m_excl[i] += tmp.m_excl[i];
  return true;
}

int InterpOracle::evalFiles(int argc, char **argv)
{
  m_out = getenv("VTM_ORACLE_EVAL");
  for (int i = 1; i < argc; i++)
  {
    if (!load(argv[i])) { fprintf(stderr, "load fail %s\n", argv[i]); return 1; }
  }
  m_enabled = true;
  finalize();
  m_enabled = false;
  return 0;
}

void InterpOracle::LS::add(const double *x, const int *idx, int nnz, double t)
{
  for (int i = 0; i < nnz; i++)
  {
    const double xi = x[i];
    double *row = &A[idx[i] * dim];
    for (int j = 0; j < nnz; j++)
    {
      row[idx[j]] += xi * x[j];
    }
    b[idx[i]] += xi * t;
  }
  tt += t * t;
  n += 1;
}

void InterpOracle::LS::merge(const LS &o)
{
  for (size_t i = 0; i < A.size(); i++) A[i] += o.A[i];
  for (size_t i = 0; i < b.size(); i++) b[i] += o.b[i];
  tt += o.tt;
  n += o.n;
}

// DCTIF (double) 출력: 4x4 블록 + 반경 R 테두리, out[(4+2R)^2]
static void dctifBlock(const CPelBuf &ref, int W, int H, int x0, int y0, const Mv &mv, bool alt, double *out)
{
  const int S  = 4 + 2 * InterpOracle::R;
  const int ix = x0 + (mv.getHor() >> 4), fx = mv.getHor() & 15;
  const int iy = y0 + (mv.getVer() >> 4), fy = mv.getVer() & 15;
  const int *cx = (alt && fx == 8) ? ALT_HPEL : LUMA_C[fx];
  const int *cy = (alt && fy == 8) ? ALT_HPEL : LUMA_C[fy];
  double tmp[(4 + 2 * InterpOracle::R + 7)][4 + 2 * InterpOracle::R];
  for (int r = 0; r < S + 7; r++)
  {
    const int yy = std::min(std::max(iy - InterpOracle::R + r - 3, 0), H - 1);
    for (int c = 0; c < S; c++)
    {
      double acc = 0;
      for (int k = 0; k < 8; k++)
      {
        const int xx = std::min(std::max(ix - InterpOracle::R + c + k - 3, 0), W - 1);
        acc += cx[k] * (double) ref.at(xx, yy);
      }
      tmp[r][c] = acc / 64.0;
    }
  }
  for (int r = 0; r < S; r++)
  {
    for (int c = 0; c < S; c++)
    {
      double acc = 0;
      for (int k = 0; k < 8; k++)
      {
        acc += cy[k] * tmp[r + k][c];
      }
      out[r * S + c] = acc / 64.0;
    }
  }
}

static inline int phaseClass(const Mv &mv)
{
  return ((mv.getHor() & 15) >> 2) * 4 + ((mv.getVer() & 15) >> 2);
}

void InterpOracle::processPicture(Picture &pic, InterPrediction *interPred)
{
  if (!m_enabled)
  {
    return;
  }
  CodingStructure &cs = *pic.cs;
  const Slice *pslice = cs.slice;
  if (pslice->isIntra())
  {
    return;
  }
  m_numPics++;
  const CPelBuf orig = pic.getTrueOrigBuf().get(COMPONENT_Y);
  const int     W    = orig.width, H = orig.height;
  const int     S    = 4 + 2 * R;

  // yvvyee: VTM xPredInterBlk 는 내부 임시 버퍼(CU 크기)의 stride 를 출력 stride 로 맞추므로
  //         출력 버퍼는 PU 크기(stride = PU 폭)여야 한다. 마지막 행 SIMD 초과 쓰기용 여유 행을 둔다.
  PelStorage predPic;

  std::vector<double> xs(2 * T);
  std::vector<int>    ix(2 * T);
  double              Y[2][(4 + 2 * R) * (4 + 2 * R)];

  for (CodingUnit *cu: cs.cus)
  {
    if (!cu->Y().valid())
    {
      continue;
    }
    if (!CU::isInter(*cu))
    {
      m_excl[0] += cu->Y().area();
      continue;
    }
    for (auto &pu: CU::traversePUs(*cu))
    {
      const double area = pu.Y().area();
      if (pu.ciipFlag) { m_excl[1] += area; continue; }
      if (cu->geoFlag) { m_excl[2] += area; continue; }
      if (cu->affine)  { m_excl[3] += area; continue; }
      const bool bi = pu.refIdx[0] >= 0 && pu.refIdx[1] >= 0;
      if (bi && cu->BcwIdx != BCW_DEFAULT) { m_excl[4] += area; continue; }
      const WPScalingParam *wp0 = pu.refIdx[0] >= 0 ? cu->slice->getWpScaling(REF_PIC_LIST_0, pu.refIdx[0]) : nullptr;
      const WPScalingParam *wp1 = pu.refIdx[1] >= 0 ? cu->slice->getWpScaling(REF_PIC_LIST_1, pu.refIdx[1]) : nullptr;
      if ((wp0 && WPScalingParam::isWeighted(wp0)) || (wp1 && WPScalingParam::isWeighted(wp1))) { m_excl[5] += area; continue; }

      bool bdof = false;
      if (bi && cs.sps->getBDOFEnabledFlag() && !cs.picHeader->getBdofDisabledFlag())
      {
        bdof = PU::isBiPredFromDifferentDirEqDistPoc(pu) && pu.Y().height >= 8 && pu.Y().width >= 8
               && pu.Y().area() >= 128 && !cu->smvdMode;
      }
      const bool dmvr = bi && pu.mergeFlag && PU::checkDMVRCondition(pu);
      if (dmvr) m_excl[6] += area;
      const int st = bi ? (bdof ? 2 : 1) : 0;

      // VTM 실제 예측 (DMVR, BDOF 포함)
      predPic.destroy();
      predPic.create(UnitArea(pic.chromaFormat, Area(0, 0, pu.lwidth(), pu.lheight() + 4)));  // PelStorage 는 원점 기준
      PelUnitBuf pb = predPic.getBuf(UnitArea(pic.chromaFormat, Area(0, 0, pu.lwidth(), pu.lheight())));
      const bool keepRefine = pu.mvRefine;
      pu.mvRefine = true;
      interPred->motionCompensation(pu, pb, REF_PIC_LIST_X, true, false);
      pu.mvRefine = keepRefine;
      const CPelBuf vtmPred = predPic.getBuf(CompArea(COMPONENT_Y, pic.chromaFormat, Area(0, 0, pu.lwidth(), pu.lheight())));

      for (int by = pu.Y().y; by < pu.Y().y + (int) pu.Y().height; by += 4)
      {
        for (int bx = pu.Y().x; bx < pu.Y().x + (int) pu.Y().width; bx += 4)
        {
          const MotionInfo &mi = cs.getMotionInfo(Position(bx, by));
          int nh = 0, ph[2] = { 0, 0 }, fr[2][2] = { { 0, 0 }, { 0, 0 } };
          for (int l = 0; l < 2; l++)
          {
            if (!(mi.interDir & (1 << l)))
            {
              continue;
            }
            const Picture *rp = cu->slice->getRefPic(RefPicList(l), mi.refIdx[l]);
            dctifBlock(rp->getRecoBuf().get(COMPONENT_Y), W, H, bx, by, mi.mv[l], mi.useAltHpelIf, Y[nh]);
            ph[nh]    = phaseClass(mi.mv[l]);
            fr[nh][0] = mi.mv[l].getHor() & 15;
            fr[nh][1] = mi.mv[l].getVer() & 15;
            if (mi.useAltHpelIf) m_excl[7] += 16;
            nh++;
          }
          if (nh != (bi ? 2 : 1))
          {
            continue;
          }
          const int fold = (((bx >> m_foldShift) + (by >> m_foldShift)) & 1);
          if (bi)
          {
            m_pairHist[st][ph[0] * NPH + ph[1]] += 16;
            m_dphHist[st][0][(fr[0][0] - fr[1][0]) & 15] += 16;
            m_dphHist[st][1][(fr[0][1] - fr[1][1]) & 15] += 16;
          }
          else
          {
            m_pairHist[st][ph[0]] += 16;
          }
          for (int py = 0; py < 4; py++)
          {
            for (int px = 0; px < 4; px++)
            {
              const double t = orig.at(bx + px, by + py);
              double       p[2][T];
              int          k = 0;
              for (int dy = -R; dy <= R; dy++)
              {
                for (int dx = -R; dx <= R; dx++, k++)
                {
                  for (int h = 0; h < nh; h++)
                  {
                    p[h][k] = Y[h][(py + R + dy) * S + (px + R + dx)];
                  }
                }
              }
              const int    cidx = R * (2 * R + 1) + R;
              const double own  = bi ? 0.5 * (p[0][cidx] + p[1][cidx]) : p[0][cidx];
              const double vtm  = vtmPred.at(bx - pu.Y().x + px, by - pu.Y().y + py);
              m_sseOwn[st] += (t - own) * (t - own);
              m_sseVtm[st] += (t - vtm) * (t - vtm);
              m_cnt[st] += 1;

              // common (A, B)
              for (k = 0; k < T; k++)
              {
                xs[k] = bi ? 0.5 * (p[0][k] + p[1][k]) : p[0][k];
                ix[k] = k;
              }
              m_common[fold][st].add(xs.data(), ix.data(), T, t);

              // phase (C)
              if (!bi)
              {
                for (k = 0; k < T; k++) { xs[k] = p[0][k]; ix[k] = ph[0] * T + k; }
                m_phase[fold][st].add(xs.data(), ix.data(), T, t);
                m_slotN[fold][st][ph[0]] += 1;
                for (k = 0; k < T; k++) { ix[k] = k; }
                m_pair[fold][st][ph[0]].add(xs.data(), ix.data(), T, t);
              }
              else
              {
                int nnz = 0;
                if (ph[0] == ph[1])
                {
                  for (k = 0; k < T; k++) { xs[k] = 0.5 * (p[0][k] + p[1][k]); ix[k] = ph[0] * T + k; }
                  nnz = T;
                }
                else
                {
                  for (k = 0; k < T; k++)
                  {
                    xs[k] = 0.5 * p[0][k]; ix[k] = ph[0] * T + k;
                    xs[T + k] = 0.5 * p[1][k]; ix[T + k] = ph[1] * T + k;
                  }
                  nnz = 2 * T;
                }
                m_phase[fold][st].add(xs.data(), ix.data(), nnz, t);
                m_slotN[fold][st][ph[0]] += 1;
                if (ph[1] != ph[0]) m_slotN[fold][st][ph[1]] += 1;
                // pair (D)
                for (k = 0; k < T; k++)
                {
                  xs[k] = 0.5 * p[0][k]; ix[k] = k;
                  xs[T + k] = 0.5 * p[1][k]; ix[T + k] = T + k;
                }
                m_pair[fold][st][ph[0] * NPH + ph[1]].add(xs.data(), ix.data(), 2 * T, t);
              }
            }
          }
        }
      }
    }
  }
  predPic.destroy();
}

// ---------------------------------------------------------------- 풀이와 평가
static std::vector<double> deltaFilter(int d);

// (A + lam I) g = b + lam g0, g0 = DCTIF(델타) : 표본이 없는 슬롯은 DCTIF 로 남는다
static bool solveRidge(const InterpOracle::LS &l, double lamRel, std::vector<double> &g, const std::vector<bool> *pin = nullptr)
{
  const std::vector<double> g0 = deltaFilter(l.dim);
  const int d = l.dim;
  double    tr = 0;
  for (int i = 0; i < d; i++) tr += l.A[i * d + i];
  if (l.n <= 0 || tr <= 0) return false;
  const double lam = lamRel * tr / d;
  std::vector<double> L(l.A);
  std::vector<double> lamv(d, lam);
  if (pin)
  {
    // 표본 부족 슬롯은 DCTIF(델타)에 고정
    for (int i = 0; i < d; i++) if ((*pin)[i / InterpOracle::T]) lamv[i] = 1e6 * (tr / d + 1.0);
  }
  for (int i = 0; i < d; i++) L[i * d + i] += lamv[i];
  // Cholesky (lower)
  for (int j = 0; j < d; j++)
  {
    double s = L[j * d + j];
    for (int k = 0; k < j; k++) s -= L[j * d + k] * L[j * d + k];
    if (s <= 0) return false;
    L[j * d + j] = std::sqrt(s);
    for (int i = j + 1; i < d; i++)
    {
      double v = L[i * d + j];
      for (int k = 0; k < j; k++) v -= L[i * d + k] * L[j * d + k];
      L[i * d + j] = v / L[j * d + j];
    }
  }
  std::vector<double> y(d);
  for (int i = 0; i < d; i++)
  {
    double v = l.b[i] + lamv[i] * g0[i];
    for (int k = 0; k < i; k++) v -= L[i * d + k] * y[k];
    y[i] = v / L[i * d + i];
  }
  g.assign(d, 0);
  for (int i = d - 1; i >= 0; i--)
  {
    double v = y[i];
    for (int k = i + 1; k < d; k++) v -= L[k * d + i] * g[k];
    g[i] = v / L[i * d + i];
  }
  return true;
}

static double sseOf(const InterpOracle::LS &l, const std::vector<double> &g)
{
  const int d = l.dim;
  double    s = l.tt;
  for (int i = 0; i < d; i++)
  {
    s -= 2 * g[i] * l.b[i];
    double r = 0;
    for (int j = 0; j < d; j++) r += l.A[i * d + j] * g[j];
    s += g[i] * r;
  }
  return s;
}

static std::vector<double> deltaFilter(int d)
{
  // 모든 25탭 슬롯의 중앙 탭 = 1
  std::vector<double> g(d, 0);
  for (int o = 0; o < d; o += InterpOracle::T) g[o + InterpOracle::R * (2 * InterpOracle::R + 1) + InterpOracle::R] = 1;
  return g;
}

void InterpOracle::finalize()
{
  if (!m_enabled || m_numPics == 0)
  {
    return;
  }
  FILE *fp = fopen(m_out.c_str(), "w");
  if (!fp)
  {
    return;
  }
  const double lamRel = m_lamRel;
  const double minPer = m_minPer;
  const char  *sname[NS] = { "uni", "bi_noBDOF", "bi_BDOF" };
  fprintf(fp, "# yvvyee InterpOracle  minPer=%g  pics=%d  lamRel=%g  postfilter=%dx%d  CV=checkerboard 2-fold foldShift=%d\n", minPer, m_numPics, lamRel, 2 * R + 1, 2 * R + 1, m_foldShift);
  fprintf(fp, "# excluded luma samples: intra/ibc %.0f ciip %.0f geo %.0f affine %.0f bcw %.0f wp %.0f | info: dmvr %.0f altHpel %.0f\n",
          m_excl[0], m_excl[1], m_excl[2], m_excl[3], m_excl[4], m_excl[5], m_excl[6], m_excl[7]);

  // A: 전 층 공유 공통 필터
  std::vector<double> gA[2];
  for (int f = 0; f < 2; f++)
  {
    LS pool; pool.init(T);
    for (int s = 0; s < NS; s++) pool.merge(m_common[f][s]);
    if (!solveRidge(pool, lamRel, gA[f])) gA[f] = deltaFilter(T);
  }
  fprintf(fp, "stratum n sse_vtm sse_own sse_C0 sse_A sse_B sse_C sse_D | in-sample: sse_A sse_B sse_C sse_D\n");
  for (int s = 0; s < NS; s++)
  {
    double c0 = 0, a = 0, bb = 0, c = 0, dd = 0, ia = 0, ib = 0, ic = 0, id = 0;
    LS allC; allC.init(T);
    LS allP; allP.init(NPH * T);
    for (int f = 0; f < 2; f++) { allC.merge(m_common[f][s]); allP.merge(m_phase[f][s]); }
    std::vector<double> gBi, gCi;
    if (!solveRidge(allC, lamRel, gBi)) gBi = deltaFilter(T);
    std::vector<bool> pinAll(NPH);
    for (int q = 0; q < NPH; q++) pinAll[q] = (m_slotN[0][s][q] + m_slotN[1][s][q]) < minPer * T;
    if (!solveRidge(allP, lamRel, gCi, &pinAll)) gCi = deltaFilter(NPH * T);
    LS poolAll; poolAll.init(T);
    for (int f = 0; f < 2; f++) for (int s2 = 0; s2 < NS; s2++) poolAll.merge(m_common[f][s2]);
    std::vector<double> gAi;
    if (!solveRidge(poolAll, lamRel, gAi)) gAi = deltaFilter(T);
    ia = sseOf(allC, gAi);
    ib = sseOf(allC, gBi);
    ic = sseOf(allP, gCi);

    for (int f = 0; f < 2; f++)
    {
      const int e = 1 - f;   // fit on f, evaluate on e
      c0 += sseOf(m_common[e][s], deltaFilter(T));
      a += sseOf(m_common[e][s], gA[f]);
      std::vector<double> gB, gC;
      if (!solveRidge(m_common[f][s], lamRel, gB)) gB = deltaFilter(T);
      bb += sseOf(m_common[e][s], gB);
      std::vector<bool> pin(NPH);
      for (int q = 0; q < NPH; q++) pin[q] = m_slotN[f][s][q] < minPer * T;
      if (!solveRidge(m_phase[f][s], lamRel, gC, &pin)) gC = deltaFilter(NPH * T);
      c += sseOf(m_phase[e][s], gC);
      const int nc = (s == 0) ? NPH : NPH * NPH;
      for (int q = 0; q < nc; q++)
      {
        const LS &tr = m_pair[f][s][q], &te = m_pair[e][s][q];
        if (te.n == 0) continue;
        std::vector<double> gD;
        const int d = tr.dim;
        if (tr.n < minPer * d || !solveRidge(tr, lamRel, gD))
        {
          // 표본 부족: C 해로 대체 (집합 포함 관계 유지)
          gD.assign(d, 0);
          if (s == 0) { for (int k = 0; k < T; k++) gD[k] = gC[q * T + k]; }
          else
          {
            const int p0 = q / NPH, p1 = q % NPH;
            for (int k = 0; k < T; k++) { gD[k] = gC[p0 * T + k]; gD[T + k] = gC[p1 * T + k]; }
          }
        }
        dd += sseOf(te, gD);
      }
    }
    // in-sample D
    {
      const int nc = (s == 0) ? NPH : NPH * NPH;
      for (int q = 0; q < nc; q++)
      {
        LS lq; lq.init(m_pair[0][s][q].dim);
        lq.merge(m_pair[0][s][q]); lq.merge(m_pair[1][s][q]);
        if (lq.n == 0) continue;
        std::vector<double> gD;
        if (!solveRidge(lq, lamRel, gD)) gD = deltaFilter(lq.dim);
        id += sseOf(lq, gD);
      }
    }
    fprintf(fp, "%s %.0f %.6e %.6e %.6e %.6e %.6e %.6e %.6e | %.6e %.6e %.6e %.6e\n", sname[s], m_cnt[s], m_sseVtm[s], m_sseOwn[s],
            c0, a, bb, c, dd, ia, ib, ic, id);
  }
  fprintf(fp, "# pair histogram (quarter-phase classes, px*4+py; bi: ph0*16+ph1)\n");
  for (int s = 0; s < NS; s++)
  {
    fprintf(fp, "hist %s", sname[s]);
    for (int q = 0; q < (s == 0 ? NPH : NPH * NPH); q++) fprintf(fp, " %.0f", m_pairHist[s][q]);
    fprintf(fp, "\n");
  }
  for (int s = 1; s < NS; s++)
  {
    for (int dir = 0; dir < 2; dir++)
    {
      fprintf(fp, "dphase %s %s", sname[s], dir ? "ver" : "hor");
      for (int q = 0; q < 16; q++) fprintf(fp, " %.0f", m_dphHist[s][dir][q]);
      fprintf(fp, "\n");
    }
  }
  fclose(fp);
  m_numPics = 0;
}
