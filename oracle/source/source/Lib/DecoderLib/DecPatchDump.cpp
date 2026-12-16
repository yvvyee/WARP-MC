/* yvvyee: 비선형 오라클 측정용 4x4 블록 패치 덤프 (stage 2b, 측정 전용)
 *
 * 환경변수: VTM_DUMP_OUT(출력), VTM_DUMP_ORIG(원본 yuv), VTM_DUMP_INBD(원본 비트깊이 8/10), VTM_DUMP_RATE(표본 비율 1/k)
 * 블록 선택과 층 정의는 EncoderLib/InterpOracle 과 같다(아핀, CIIP, GEO, BCW 비기본, WP 제외).
 * 레코드(int16 x REC): stratum, sliceQP, POC, x, y, fx0, fy0, fx1, fy1, 0,
 *   hyp0 DCTIF 12x12 (x4 고정소수), hyp1 DCTIF 12x12 (x4, 단방향은 0), 원본 4x4, VTM 실제 예측 4x4
 * VTM_DUMP_INTWIN : 가설별 참조 정수 창 20x20 (좌상단 = 정수 MV 위치 - 8) 2개를 뒤에 붙인다 (1130)
 * VTM_DUMP_CODEMAP: INTWIN 에 더해 확장 머리부 6개(imv, mergeFlag, 가설1 격자 오프셋, dPOC0, dPOC1, (w<<8)|h)와
 *                   가설별 참조 부호화 구조 지도 20x20 (DecPatchDump.h 의 비트 배치) 2개를 붙인다 (1936)
 */
#include "DecPatchDump.h"
#include "CommonLib/InterPrediction.h"
#include "CommonLib/UnitTools.h"
#include "CommonLib/CodingStructure.h"
#include "CommonLib/Slice.h"
#include "CommonLib/LoopFilter.h"
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <string>
#include <iterator>

static const int LUMA_C[16][8] = {
  { 0, 0, 0, 64, 0, 0, 0, 0 },         { 0, 1, -3, 63, 4, -2, 1, 0 },     { -1, 2, -5, 62, 8, -3, 1, 0 },
  { -1, 3, -8, 60, 13, -4, 1, 0 },     { -1, 4, -10, 58, 17, -5, 1, 0 },  { -1, 4, -11, 52, 26, -8, 3, -1 },
  { -1, 3, -9, 47, 31, -10, 4, -1 },   { -1, 4, -11, 45, 34, -10, 4, -1 }, { -1, 4, -11, 40, 40, -11, 4, -1 },
  { -1, 4, -10, 34, 45, -11, 4, -1 },  { -1, 4, -10, 31, 47, -9, 3, -1 }, { -1, 3, -8, 26, 52, -11, 4, -1 },
  { 0, 1, -5, 17, 58, -10, 4, -1 },    { 0, 1, -4, 13, 60, -8, 3, -1 },   { 0, 1, -3, 8, 62, -5, 2, -1 },
  { 0, 1, -2, 4, 63, -3, 1, 0 } };
static const int ALT_HPEL[8] = { 0, 3, 9, 20, 20, 9, 3, 0 };

DecPatchDump &DecPatchDump::get()
{
  static DecPatchDump inst;
  return inst;
}

static void bsHook(int poc, int edgeDir, int x, int y, int bs) { DecPatchDump::get().noteBS(poc, edgeDir, x, y, bs); }

void DecPatchDump::noteBS(int poc, int edgeDir, int x, int y, int bs)
{
  // 4x4 단위 좌표와 bS 를 묶어 보관 (y4<<13 | x4<<2 | bs), 지도 생성 시 전개
  m_hookCalls[poc]++;
  m_bs[edgeDir & 1][poc].push_back((uint32_t) (((y >> 2) << 13) | ((x >> 2) << 2) | (bs & 3)));
}

void DecPatchDump::buildMap(Picture &pic)
{
  CodingStructure &cs = *pic.cs;
  const int W = pic.lwidth(), H = pic.lheight(), poc = pic.getPOC();
  PicMap m;
  m.w4 = (W + 3) >> 2; m.h4 = (H + 3) >> 2;
  m.u.assign((size_t) m.w4 * m.h4, 0);
  for (const CodingUnit *cu: cs.cus)
  {
    if (!cu->Y().valid()) continue;
    const uint16_t intra = CU::isIntra(*cu) ? 1 : 0;
    const uint16_t qp    = (uint16_t) std::min(63, std::max(0, (int) cu->qp));
    int nTu = 0;
    auto fill = [&](const Area &a, uint16_t cbf) {
      const int x0 = a.x >> 2, y0 = a.y >> 2, x1 = std::min(m.w4, (int) (a.x + a.width + 3) >> 2), y1 = std::min(m.h4, (int) (a.y + a.height + 3) >> 2);
      for (int uy = y0; uy < y1; uy++)
        for (int ux = x0; ux < x1; ux++)
        {
          uint16_t v = (uint16_t) ((1 << 14) | (qp << 8) | (intra << 7) | (cbf << 6));
          if (ux == x0) v |= 1;
          if (uy == y0) v |= 2;
          m.u[(size_t) uy * m.w4 + ux] = v;
        }
    };
    for (const auto &tu: CU::traverseTUs(*cu))
    {
      if (!tu.Y().valid()) continue;
      fill(tu.Y(), TU::getCbf(tu, COMPONENT_Y) ? 1 : 0);
      nTu++;
    }
    if (nTu == 0) fill(cu->Y(), 0);
  }
  for (int d = 0; d < 2; d++)
  {
    auto it = m_bs[d].find(poc);
    if (it == m_bs[d].end()) continue;
    for (uint32_t e: it->second)
    {
      const int y4 = (int) (e >> 13), x4 = (int) ((e >> 2) & 0x7FF), bs = (int) (e & 3);
      if (x4 < m.w4 && y4 < m.h4) m.u[(size_t) y4 * m.w4 + x4] |= (uint16_t) (bs << (d == 0 ? 2 : 4));
    }
    m_bs[d].erase(it);
  }
  {
    // yvvyee: 진단 — 화면 단위 집계 (TU 좌측 경계 단위 수, 그중 bS>0, 훅 호출 수)
    long long nEdge = 0, nBs = 0;
    for (uint16_t v: m.u) { if (v & 1) { nEdge++; if ((v >> 2) & 3) nBs++; } }
    fprintf(stderr, "CODEMAP poc %d units %zu tuLeftEdge %lld bsPos %lld hookCalls %lld intraSlice %d\n", poc, m.u.size(), nEdge, nBs, m_hookCalls[poc], cs.slice->isIntra() ? 1 : 0);
    m_hookCalls.erase(poc);
  }
  if (const char *dd = getenv("VTM_CODEMAP_DUMP"))   // yvvyee: VTM-23.8_nn RefCodeMap 과 비트 비교용 POC 별 지도 파일
  {
    const std::string fn = std::string(dd) + "/poc_" + std::to_string(poc) + ".map";
    if (FILE *fp = fopen(fn.c_str(), "wb"))
    {
      const int32_t hdr[2] = { m.w4, m.h4 };
      fwrite(hdr, sizeof(int32_t), 2, fp); fwrite(m.u.data(), sizeof(uint16_t), m.u.size(), fp); fclose(fp);
    }
  }
  m_maps[poc] = std::move(m);
  // 오래된 항목 정리 (RA 참조 거리는 GOP 두 개 이내)
  for (auto it = m_maps.begin(); it != m_maps.end();)
    it = (std::abs(it->first - poc) > 96) ? m_maps.erase(it) : std::next(it);
  for (int d = 0; d < 2; d++)
    for (auto it = m_bs[d].begin(); it != m_bs[d].end();)
      it = (std::abs(it->first - poc) > 96) ? m_bs[d].erase(it) : std::next(it);
}

DecPatchDump::DecPatchDump()
{
  const char *o = getenv("VTM_DUMP_OUT"), *g = getenv("VTM_DUMP_ORIG");
  if (!o || !g)
  {
    return;
  }
  m_fp   = fopen(o, "wb");
  m_orig = fopen(g, "rb");
  if (!m_orig && m_fp)
  {
    fclose(m_fp);
    m_fp = nullptr;
  }
  if (const char *e = getenv("VTM_DUMP_INBD")) m_inBd = atoi(e);
  if (const char *e = getenv("VTM_DUMP_RATE")) m_rate = atoi(e);
  m_intWin = getenv("VTM_DUMP_INTWIN") != nullptr;
  m_codeMap = getenv("VTM_DUMP_CODEMAP") != nullptr;
  m_tile    = getenv("VTM_DUMP_TILE") != nullptr;
  if (m_tile) m_codeMap = true;
  if (m_codeMap)
  {
    m_intWin   = true;
    g_lfBsHook = bsHook;
  }
}

DecPatchDump::~DecPatchDump()
{
  if (m_fp) { fclose(m_fp); fprintf(stderr, "DecPatchDump records %lld\n", m_nRec); }
  if (m_orig) fclose(m_orig);
}

static void dctifWin(const CPelBuf &ref, int W, int H, int x0, int y0, const Mv &mv, bool alt, double *out)
{
  const int S  = DecPatchDump::WS, R = DecPatchDump::RW;
  const int ix = x0 + (mv.getHor() >> 4), fx = mv.getHor() & 15;
  const int iy = y0 + (mv.getVer() >> 4), fy = mv.getVer() & 15;
  const int *cx = (alt && fx == 8) ? ALT_HPEL : LUMA_C[fx];
  const int *cy = (alt && fy == 8) ? ALT_HPEL : LUMA_C[fy];
  double tmp[DecPatchDump::WS + 7][DecPatchDump::WS];
  for (int r = 0; r < S + 7; r++)
  {
    const int yy = std::min(std::max(iy - R + r - 3, 0), H - 1);
    for (int c = 0; c < S; c++)
    {
      double acc = 0;
      for (int k = 0; k < 8; k++)
      {
        const int xx = std::min(std::max(ix - R + c + k - 3, 0), W - 1);
        acc += cx[k] * (double) ref.at(xx, yy);
      }
      tmp[r][c] = acc / 64.0;
    }
  }
  for (int r = 0; r < S; r++)
    for (int c = 0; c < S; c++)
    {
      double acc = 0;
      for (int k = 0; k < 8; k++) acc += cy[k] * tmp[r + k][c];
      out[r * S + c] = acc / 64.0;
    }
}

static inline int16_t q4(double v)
{
  double r = std::round(v * 4.0);
  return (int16_t) std::min(32767.0, std::max(-32768.0, r));
}

void DecPatchDump::processPicture(Picture &pic, InterPrediction *interPred)
{
  if (!m_fp)
  {
    return;
  }
  CodingStructure &cs = *pic.cs;
  if (m_codeMap) buildMap(pic);   // 인트라 화면도 참조가 되므로 먼저 지도를 만든다
  if (cs.slice->isIntra())
  {
    return;
  }
  const int W = pic.lwidth(), H = pic.lheight(), poc = pic.getPOC();
  // 원본 휘도 읽기 (4:2:0, 프레임 인덱스 = POC)
  const int    bps   = m_inBd > 8 ? 2 : 1;
  const long long frameBytes = (long long) W * H * 3 / 2 * bps;
  m_origY.resize((size_t) W * H);
  fseeko(m_orig, (off_t) frameBytes * poc, SEEK_SET);
  if (bps == 1)
  {
    std::vector<uint8_t> buf((size_t) W * H);
    if (fread(buf.data(), 1, buf.size(), m_orig) != buf.size()) return;
    for (size_t i = 0; i < buf.size(); i++) m_origY[i] = (int16_t) (buf[i] << 2);
  }
  else
  {
    if (fread(m_origY.data(), 2, (size_t) W * H, m_orig) != (size_t) W * H) return;
  }

  // yvvyee: VTM xPredInterBlk 는 내부 임시 버퍼(CU 크기)의 stride 를 출력 stride 로 맞추므로
  //         출력 버퍼는 PU 크기(stride = PU 폭)여야 한다. 마지막 행 SIMD 초과 쓰기용 여유 행을 둔다.
  PelStorage predPic;
  std::vector<int16_t> rec(REC + 2 * IW * IW + HX + 2 * IW * IW);
  double Y[2][WS * WS];

  for (CodingUnit *cu: cs.cus)
  {
    if (!cu->Y().valid() || !CU::isInter(*cu) || cu->geoFlag || cu->affine)
    {
      continue;
    }
    for (auto &pu: CU::traversePUs(*cu))
    {
      if (pu.ciipFlag) continue;
      const bool bi = pu.refIdx[0] >= 0 && pu.refIdx[1] >= 0;
      if (bi && cu->BcwIdx != BCW_DEFAULT) continue;
      const WPScalingParam *wp0 = pu.refIdx[0] >= 0 ? cu->slice->getWpScaling(REF_PIC_LIST_0, pu.refIdx[0]) : nullptr;
      const WPScalingParam *wp1 = pu.refIdx[1] >= 0 ? cu->slice->getWpScaling(REF_PIC_LIST_1, pu.refIdx[1]) : nullptr;
      if ((wp0 && WPScalingParam::isWeighted(wp0)) || (wp1 && WPScalingParam::isWeighted(wp1))) continue;
      bool bdof = false;
      if (bi && cs.sps->getBDOFEnabledFlag() && !cs.picHeader->getBdofDisabledFlag())
      {
        bdof = PU::isBiPredFromDifferentDirEqDistPoc(pu) && pu.Y().height >= 8 && pu.Y().width >= 8
               && pu.Y().area() >= 128 && !cu->smvdMode;
      }
      const int st = bi ? (bdof ? 2 : 1) : 0;

      if (m_tile)
      {
        // yvvyee: 타일 모드 — PU 단위 표본, PU 의 타일 전부 기록 (stage4_integration.md 11.5절)
        const unsigned hp = (unsigned) poc * 73856093u ^ (unsigned) pu.Y().x * 19349663u ^ (unsigned) pu.Y().y * 83492791u;
        if ((hp >> 7) % (unsigned) m_rate != 0) continue;
        predPic.destroy();
        predPic.create(UnitArea(pic.chromaFormat, Area(0, 0, pu.lwidth(), pu.lheight() + 4)));
        PelUnitBuf pb = predPic.getBuf(UnitArea(pic.chromaFormat, Area(0, 0, pu.lwidth(), pu.lheight())));
        const bool keep = pu.mvRefine; pu.mvRefine = true;
        interPred->motionCompensation(pu, pb, REF_PIC_LIST_X, true, false);
        pu.mvRefine = keep;
        const CPelBuf vp = predPic.getBuf(CompArea(COMPONENT_Y, pic.chromaFormat, Area(0, 0, pu.lwidth(), pu.lheight())));
        const int PW = (int) pu.Y().width, PH = (int) pu.Y().height;
        std::vector<int16_t> r(RECT);
        for (int ty = 0; ty < PH; ty += TT)
          for (int tx = 0; tx < PW; tx += TT)
          {
            const int tw = std::min(TT, PW - tx), th = std::min(TT, PH - ty);
            const int bx = pu.Y().x + tx, by = pu.Y().y + ty;
            const MotionInfo &mi = cs.getMotionInfo(Position(bx, by));
            int nh = 0, lists[2] = { -1, -1 };
            for (int l = 0; l < 2; l++) if (mi.interDir & (1 << l)) lists[nh++] = l;
            if (nh != (bi ? 2 : 1)) continue;
            std::fill(r.begin(), r.end(), 0);
            int k = 0;
            r[k++] = st; r[k++] = cu->slice->getSliceQp(); r[k++] = poc; r[k++] = pu.Y().x; r[k++] = pu.Y().y; r[k++] = PW; r[k++] = PH;
            r[k++] = tx; r[k++] = ty; r[k++] = tw; r[k++] = th;
            for (int hh = 0; hh < 2; hh++) { if (hh < nh) { const Mv &mv = mi.mv[lists[hh]]; r[k++] = mv.getHor() & 15; r[k++] = mv.getVer() & 15; } else { r[k++] = -1; r[k++] = -1; } }
            for (int hh = 0; hh < 2; hh++) { if (hh < nh) { const Mv &mv = mi.mv[lists[hh]]; r[k++] = (int16_t) ((((bx + (mv.getHor() >> 4)) & 7) << 3) | ((by + (mv.getVer() >> 4)) & 7)); } else r[k++] = 0; }
            r[k++] = (int16_t) cu->imv; r[k++] = pu.mergeFlag ? 1 : 0;
            for (int hh = 0; hh < 2; hh++) r[k++] = (hh < nh) ? (int16_t) (cu->slice->getRefPic(RefPicList(lists[hh]), mi.refIdx[lists[hh]])->getPOC() - poc) : 0;
            r[k++] = nh;
            k = 32;
            // 가설별 정수 창 (tw+16)x(th+16), 32x32 고정 길이 (stride 32)
            for (int hh = 0; hh < 2; hh++)
            {
              if (hh < nh)
              {
                const int l = lists[hh]; const Picture *rp = cu->slice->getRefPic(RefPicList(l), mi.refIdx[l]); const CPelBuf rb = rp->getRecoBuf().get(COMPONENT_Y);
                const int ix0 = bx + (mi.mv[l].getHor() >> 4) - 8, iy0 = by + (mi.mv[l].getVer() >> 4) - 8;
                for (int y = 0; y < th + 16; y++)
                  for (int x = 0; x < tw + 16; x++)
                    r[k + y * TW + x] = rb.at(std::min(std::max(ix0 + x, 0), W - 1), std::min(std::max(iy0 + y, 0), H - 1));
              }
              k += TW * TW;
            }
            // 가설별 지도 창
            for (int hh = 0; hh < 2; hh++)
            {
              if (hh < nh)
              {
                const int l = lists[hh]; const Picture *rp = cu->slice->getRefPic(RefPicList(l), mi.refIdx[l]);
                auto it = m_maps.find(rp->getPOC()); const PicMap *pm = (it == m_maps.end()) ? nullptr : &it->second;
                const int ix0 = bx + (mi.mv[l].getHor() >> 4) - 8, iy0 = by + (mi.mv[l].getVer() >> 4) - 8;
                for (int y = 0; y < th + 16; y++)
                  for (int x = 0; x < tw + 16; x++)
                  {
                    if (!pm) continue;
                    const int cx = std::min(std::max(ix0 + x, 0), W - 1), cy = std::min(std::max(iy0 + y, 0), H - 1);
                    const uint16_t u = pm->u[(size_t) (cy >> 2) * pm->w4 + (cx >> 2)];
                    uint16_t v = (uint16_t) (u & 0x7FC0);
                    if ((cx & 3) == 0) v |= (uint16_t) (u & 0x000D);
                    if ((cy & 3) == 0) v |= (uint16_t) (u & 0x0032);
                    r[k + y * TW + x] = (int16_t) v;
                  }
              }
              k += TW * TW;
            }
            // 원본 타일, VTM 예측 타일 (16x16 고정, stride 16)
            for (int y = 0; y < th; y++) for (int x = 0; x < tw; x++) r[k + y * TT + x] = m_origY[(size_t) (by + y) * W + bx + x];
            k += TT * TT;
            for (int y = 0; y < th; y++) for (int x = 0; x < tw; x++) r[k + y * TT + x] = vp.at(tx + x, ty + y);
            k += TT * TT;
            fwrite(r.data(), sizeof(int16_t), RECT, m_fp);
            m_nRec++;
          }
        continue;
      }

      bool predDone = false;
      CPelBuf vtmPred;
      for (int by = pu.Y().y; by < pu.Y().y + (int) pu.Y().height; by += 4)
      {
        for (int bx = pu.Y().x; bx < pu.Y().x + (int) pu.Y().width; bx += 4)
        {
          const unsigned h = (unsigned) poc * 73856093u ^ (unsigned) bx * 19349663u ^ (unsigned) by * 83492791u;
          if ((h >> 7) % (unsigned) m_rate != 0)
          {
            continue;
          }
          if (!predDone)
          {
            predPic.destroy();
            predPic.create(UnitArea(pic.chromaFormat, Area(0, 0, pu.lwidth(), pu.lheight() + 4)));  // PelStorage 는 원점 기준
            PelUnitBuf pb = predPic.getBuf(UnitArea(pic.chromaFormat, Area(0, 0, pu.lwidth(), pu.lheight())));
            const bool keep = pu.mvRefine;
            pu.mvRefine = true;
            interPred->motionCompensation(pu, pb, REF_PIC_LIST_X, true, false);
            pu.mvRefine = keep;
            vtmPred  = predPic.getBuf(CompArea(COMPONENT_Y, pic.chromaFormat, Area(0, 0, pu.lwidth(), pu.lheight())));
            predDone = true;
          }
          const MotionInfo &mi = cs.getMotionInfo(Position(bx, by));
          int nh = 0, fr[2][2] = { { -1, -1 }, { -1, -1 } };
          for (int l = 0; l < 2; l++)
          {
            if (!(mi.interDir & (1 << l))) continue;
            const Picture *rp = cu->slice->getRefPic(RefPicList(l), mi.refIdx[l]);
            dctifWin(rp->getRecoBuf().get(COMPONENT_Y), W, H, bx, by, mi.mv[l], mi.useAltHpelIf, Y[nh]);
            fr[nh][0] = mi.mv[l].getHor() & 15;
            fr[nh][1] = mi.mv[l].getVer() & 15;
            nh++;
          }
          if (nh != (bi ? 2 : 1)) continue;
          const int nh0 = (mi.interDir & 1) ? 0 : 1;  // 가설 0 의 참조 목록
          int k = 0;
          rec[k++] = st; rec[k++] = cu->slice->getSliceQp(); rec[k++] = poc; rec[k++] = bx; rec[k++] = by;
          rec[k++] = fr[0][0]; rec[k++] = fr[0][1]; rec[k++] = fr[1][0]; rec[k++] = fr[1][1];
          // yvvyee: 가설 0 참조 블록 좌상단의 8x8 격자 오프셋 (x&7)<<3 | (y&7)
          rec[k++] = (int16_t) ((((bx + (mi.mv[nh0].getHor() >> 4)) & 7) << 3) | ((by + (mi.mv[nh0].getVer() >> 4)) & 7));
          for (int h2 = 0; h2 < 2; h2++)
            for (int i = 0; i < WS * WS; i++) rec[k++] = (h2 < nh) ? q4(Y[h2][i]) : 0;
          for (int y = 0; y < 4; y++)
            for (int x = 0; x < 4; x++) rec[k++] = m_origY[(size_t) (by + y) * W + bx + x];
          for (int y = 0; y < 4; y++)
            for (int x = 0; x < 4; x++) rec[k++] = vtmPred.at(bx - pu.Y().x + x, by - pu.Y().y + y);
          if (m_intWin)
          {
            // yvvyee: 가설별 참조 정수 화소 창 20x20, 좌상단 (정수 MV 위치 - 8). 단방향은 두 번째 창을 0 으로 채운다
            int hcount = 0;
            for (int l = 0; l < 2; l++)
            {
              if (!(mi.interDir & (1 << l))) continue;
              const Picture *rp = cu->slice->getRefPic(RefPicList(l), mi.refIdx[l]);
              const CPelBuf  rb = rp->getRecoBuf().get(COMPONENT_Y);
              const int ix0 = bx + (mi.mv[l].getHor() >> 4) - 8, iy0 = by + (mi.mv[l].getVer() >> 4) - 8;
              for (int y = 0; y < IW; y++)
                for (int x = 0; x < IW; x++)
                  rec[k++] = rb.at(std::min(std::max(ix0 + x, 0), W - 1), std::min(std::max(iy0 + y, 0), H - 1));
              hcount++;
            }
            for (; hcount < 2; hcount++)
              for (int i = 0; i < IW * IW; i++) rec[k++] = 0;
          }
          if (m_codeMap)
          {
            // yvvyee: 확장 머리부
            int lists[2] = { -1, -1 }, nl = 0;
            for (int l = 0; l < 2; l++)
              if (mi.interDir & (1 << l)) lists[nl++] = l;
            const int l1 = nl > 1 ? lists[1] : -1;
            rec[k++] = (int16_t) cu->imv;
            rec[k++] = (int16_t) (pu.mergeFlag ? 1 : 0);
            rec[k++] = l1 < 0 ? 0 : (int16_t) ((((bx + (mi.mv[l1].getHor() >> 4)) & 7) << 3) | ((by + (mi.mv[l1].getVer() >> 4)) & 7));
            for (int hh = 0; hh < 2; hh++)
              rec[k++] = (hh < nl) ? (int16_t) (cu->slice->getRefPic(RefPicList(lists[hh]), mi.refIdx[lists[hh]])->getPOC() - poc) : 0;
            rec[k++] = (int16_t) (((pu.lwidth() >> 2) << 8) | (pu.lheight() >> 2));   // 4화소 단위 (128<<8 은 int16 범위 초과)
            // yvvyee: 가설별 참조 부호화 구조 지도 20x20 (창과 같은 좌표, 화면 밖은 가장자리 복제)
            for (int hh = 0; hh < 2; hh++)
            {
              if (hh >= nl)
              {
                for (int i = 0; i < IW * IW; i++) rec[k++] = 0;
                continue;
              }
              const int l = lists[hh];
              const Picture *rp = cu->slice->getRefPic(RefPicList(l), mi.refIdx[l]);
              auto it = m_maps.find(rp->getPOC());
              const PicMap *pm = (it == m_maps.end()) ? nullptr : &it->second;
              const int ix0 = bx + (mi.mv[l].getHor() >> 4) - 8, iy0 = by + (mi.mv[l].getVer() >> 4) - 8;
              for (int y = 0; y < IW; y++)
                for (int x = 0; x < IW; x++)
                {
                  if (!pm) { rec[k++] = 0; continue; }
                  const int cx = std::min(std::max(ix0 + x, 0), W - 1), cy = std::min(std::max(iy0 + y, 0), H - 1);
                  const uint16_t u = pm->u[(size_t) (cy >> 2) * pm->w4 + (cx >> 2)];
                  uint16_t v = (uint16_t) (u & 0x7FC0);                       // cbf, 인트라, QP, 유효
                  if ((cx & 3) == 0) v |= (uint16_t) (u & 0x000D);            // 좌측 경계 플래그와 bS 는 단위 첫 열에서만
                  if ((cy & 3) == 0) v |= (uint16_t) (u & 0x0032);            // 상단 경계 플래그와 bS 는 단위 첫 행에서만
                  rec[k++] = (int16_t) v;
                }
            }
          }
          fwrite(rec.data(), sizeof(int16_t), k, m_fp);
          m_nRec++;
        }
      }
    }
  }
  predPic.destroy();
}
