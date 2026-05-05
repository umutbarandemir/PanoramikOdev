"""
Pipeline:
  1. Görüntü Yükleme
  2. SIFT ile Anahtar Nokta Tespiti & Descriptor Hesaplama
  3. BFMatcher + Lowe's Ratio Test ile Özellik Eşleştirme
  4. RANSAC ile Homografi Matrisi Hesaplama
  5. Perspektif Dönüşümü (Warping)
  6. Görüntü Birleştirme & Alpha Blending

NOT: cv2.Stitcher veya benzeri hazır panorama fonksiyonları kullanılmamıştır.
     Tüm adımlar manuel olarak kontrol edilmektedir.
=======================================================================
"""

import cv2
import numpy as np
import os
import sys

# -----------------------------------------------------------------------
# YARDIMCI FONKSIYONLAR
# -----------------------------------------------------------------------

def goruntu_yukle(yol: str) -> np.ndarray:
    """
    Verilen yoldan görüntüyü yükler ve BGR formatında döndürür.
    """
    img = cv2.imread(yol)
    if img is None:
        raise FileNotFoundError(f"Görüntü yüklenemedi: {yol}")
    return img


def ara_sonuclari_kaydet(img: np.ndarray, isim: str, cikti_klas: str) -> None:
    """
    Ara sonuçları diske kaydeder (debug amaçlı).
    """
    os.makedirs(cikti_klas, exist_ok=True)
    yol = os.path.join(cikti_klas, isim)
    cv2.imwrite(yol, img)
    print(f"  [Kaydedildi] {yol}")


# -----------------------------------------------------------------------
# ADIM 2: SIFT ANAHTAR NOKTA TESPİTİ & DESCRIPTOR HESAPLAMA
# -----------------------------------------------------------------------

def sift_keypoint_ve_descriptor(img: np.ndarray):
    """
    SIFT (Scale-Invariant Feature Transform) algoritması kullanarak
    görüntüdeki anahtar noktaları ve descriptor'larını hesaplar.

    SIFT Teorisi:
    -------------
    - DoG (Difference of Gaussians) ile ölçek-uzayı extremum'ları bulunur.
    - Her extremum için hassas konum + ölçek belirlenir.
    - Düşük kontrast / kenar noktaları elenir.
    - Dominant gradyan yönü kullanılarak yönelim (orientation) atanır.
    - 4x4 blok üzerinde 8 yönlü histogram → 128-boyutlu descriptor üretilir.
    - Descriptor L2-normalize edilerek ışık değişimlerine karşı dayanıklı hale getirilir.

    Parametreler:
    -------------
    img : BGR görüntü

    Döndürür:
    ---------
    keypoints : cv2.KeyPoint listesi
    descriptors : (N, 128) float32 numpy dizisi
    """
    # Gri tonlamaya çevir (SIFT gri görüntü üzerinde çalışır)
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # SIFT nesnesi oluştur
    # nfeatures=0 → sınırsız nokta
    # nOctaveLayers=3 → her oktavda Gauss katman sayısı
    # contrastThreshold=0.04 → düşük kontrast filtresi
    # edgeThreshold=10 → kenar filtresi
    # sigma=1.6 → başlangıç Gauss sigma'sı
    sift = cv2.SIFT_create(
        nfeatures=0,
        nOctaveLayers=3,
        contrastThreshold=0.04,
        edgeThreshold=10,
        sigma=1.6
    )

    keypoints, descriptors = sift.detectAndCompute(gri, None)
    print(f"  SIFT → {len(keypoints)} anahtar nokta bulundu.")
    return keypoints, descriptors


# -----------------------------------------------------------------------
# ADIM 3: ÖZELLIK EŞLEŞTİRME (BFMatcher + Lowe's Ratio Test)
# -----------------------------------------------------------------------

def ozellikleri_eslestir(desc1: np.ndarray, desc2: np.ndarray,
                          oran_esigi: float = 0.75):
    """
    İki görüntünün descriptor'larını BFMatcher (Brute-Force) ile eşleştirir
    ve Lowe's Ratio Test uygulayarak yanlış eşleşmeleri eler.

    Lowe's Ratio Test (2004):
    -------------------------
    Her anahtar nokta için en yakın 2 komşu bulunur (k=2).
    En yakın komşunun mesafesi / 2. en yakın komşunun mesafesi < eşik
    koşulu sağlanıyorsa eşleşme "iyi" kabul edilir.
    Tipik eşik: 0.75 (Lowe'un orijinal önerisi)

    Neden gerekli?
    --------------
    Birden fazla noktanın benzer descriptor'ı varsa yanlış eşleşme (false
    match) oluşur. Ratio test bu ambiguity'yi ölçerek filtreler.

    Parametreler:
    -------------
    desc1, desc2 : (N, 128) ve (M, 128) descriptor dizileri
    oran_esigi   : Lowe ratio test eşiği (varsayılan 0.75)

    Döndürür:
    ---------
    iyi_eslesmeler : cv2.DMatch listesi
    """
    # L2 normuna göre brute-force matcher (SIFT için L2 kullanılır)
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    # Her descriptor için 2 en yakın komşuyu bul
    knn_eslesmeler = bf.knnMatch(desc1, desc2, k=2)

    # Lowe's Ratio Test uygula
    iyi_eslesmeler = []
    for m, n in knn_eslesmeler:
        if m.distance < oran_esigi * n.distance:
            iyi_eslesmeler.append(m)

    print(f"  Eşleştirme → {len(knn_eslesmeler)} aday, "
          f"{len(iyi_eslesmeler)} iyi eşleşme (ratio={oran_esigi})")
    return iyi_eslesmeler


# -----------------------------------------------------------------------
# ADIM 4: HOMOGRAFİ HESAPLAMA (RANSAC)
# -----------------------------------------------------------------------

def homografi_hesapla(kp1, kp2, eslesmeler, ransac_esigi: float = 4.0):
    """
    Eşleşmiş anahtar nokta çiftlerinden 3x3 Homografi matrisi hesaplar.
    Outlier'ları elemek için RANSAC (Random Sample Consensus) kullanılır.

    Homografi Teorisi:
    ------------------
    İki görüntü düzlemi arasındaki projektif dönüşüm 3x3 H matrisiyle
    temsil edilir:

        [x']     [h00 h01 h02] [x]
        [y']  ~  [h10 h11 h12] [y]
        [w']     [h20 h21 h22] [1]

    Normalize: x'' = x'/w', y'' = y'/w'

    H'nin 8 serbestlik derecesi vardır (ölçek sabit kabul edilirse).
    En az 4 nokta çifti gerekir.

    DLT (Direct Linear Transform) yöntemi:
    ---------------------------------------
    Her nokta çifti (x,y) ↔ (x',y') iki denklem üretir.
    4+ çift için: A · h = 0 sistemi kurulur.
    SVD ile en küçük tekil değere karşılık gelen vektör H olur.

    RANSAC:
    -------
    1. Rastgele 4 nokta çifti seç → H hesapla
    2. Tüm noktaları H ile dönüştür → yeniden projeksiyon hatası hesapla
    3. Hata < eşik olan noktaları "inlier" say
    4. En fazla inlier'a sahip H'yi sakla
    5. Tüm inlier'larla final H'yi yeniden hesapla

    Parametreler:
    -------------
    kp1, kp2       : Kaynak ve hedef görüntünün KeyPoint listeleri
    eslesmeler     : cv2.DMatch listesi
    ransac_esigi   : RANSAC yeniden projeksiyon hata eşiği (piksel)

    Döndürür:
    ---------
    H     : 3x3 Homografi matrisi (None döndürebilir)
    maske : İnlier maskesi
    """
    MIN_ESLEME = 4
    if len(eslesmeler) < MIN_ESLEME:
        print(f"  [UYARI] Yeterli eşleşme yok ({len(eslesmeler)} < {MIN_ESLEME})")
        return None, None

    # Eşleşen nokta koordinatlarını çıkar
    src_pts = np.float32(
        [kp1[m.queryIdx].pt for m in eslesmeler]
    ).reshape(-1, 1, 2)

    dst_pts = np.float32(
        [kp2[m.trainIdx].pt for m in eslesmeler]
    ).reshape(-1, 1, 2)

    # RANSAC ile Homografi hesapla
    # cv2.RANSAC → RANSAC algoritması
    # ransacReprojThreshold → piksel cinsinden inlier eşiği
    # confidence=0.995 → istenen güven seviyesi
    # maxIters=2000 → maksimum RANSAC iterasyonu
    H, maske = cv2.findHomography(
        src_pts,
        dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_esigi,
        confidence=0.995,
        maxIters=2000
    )

    if H is None:
        print("  [UYARI] Homografi hesaplanamadı!")
        return None, None

    inlier_sayisi = int(maske.sum())
    print(f"  Homografi → {inlier_sayisi}/{len(eslesmeler)} inlier, "
          f"RANSAC eşiği={ransac_esigi}px")
    return H, maske


# -----------------------------------------------------------------------
# ADIM 5: GÖRÜNTÜ WARPING (Perspektif Dönüşümü)
# -----------------------------------------------------------------------

def kansvas_boyutunu_hesapla(img1: np.ndarray, img2: np.ndarray,
                              H: np.ndarray):
    """
    Homografi uygulandığında oluşacak birleşik görüntünün boyutunu ve
    öteleme (translation) matrisini hesaplar.

    İşlem:
    ------
    img1'in köşe noktaları H ile dönüştürülür.
    img2'nin köşeleriyle birleştirilerek kapsayıcı alan belirlenir.
    Negatif koordinatlar için öteleme matrisi oluşturulur.

    Döndürür:
    ---------
    (genislik, yukseklik) : Tuval boyutu
    T                     : 3x3 öteleme matrisi
    """
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    # img1'in 4 köşesi
    img1_koseler = np.float32([
        [0, 0], [w1, 0], [w1, h1], [0, h1]
    ]).reshape(-1, 1, 2)

    # img2'nin 4 köşesi (sabit - referans görüntü)
    img2_koseler = np.float32([
        [0, 0], [w2, 0], [w2, h2], [0, h2]
    ]).reshape(-1, 1, 2)

    # img1 köşelerini H ile dönüştür
    img1_donusturulmus = cv2.perspectiveTransform(img1_koseler, H)

    # Tüm köşeleri birleştir
    tum_koseler = np.concatenate([img2_koseler, img1_donusturulmus], axis=0)

    # Min ve max koordinatları bul
    [x_min, y_min] = tum_koseler.min(axis=0).ravel().astype(int)
    [x_max, y_max] = tum_koseler.max(axis=0).ravel().astype(int)

    # Negatif koordinatlar için öteleme
    oteleme_x = -x_min if x_min < 0 else 0
    oteleme_y = -y_min if y_min < 0 else 0

    # Öteleme matrisi
    T = np.array([
        [1, 0, oteleme_x],
        [0, 1, oteleme_y],
        [0, 0, 1]
    ], dtype=np.float64)

    genislik  = x_max - x_min
    yukseklik = y_max - y_min

    print(f"  Tuval boyutu → {genislik} x {yukseklik} px  "
          f"(öteleme: dx={oteleme_x}, dy={oteleme_y})")
    return (genislik, yukseklik), T


def goruntuleri_warpla(img1: np.ndarray, img2: np.ndarray,
                        H: np.ndarray):
    """
    img1'i H homografisi ile img2'nin referans sistemine göre dönüştürür
    ve iki görüntüyü ortak tuval üzerinde hizalar.

    Perspektif Dönüşümü (Warping):
    --------------------------------
    Çıkış pikselinin koordinatı H^{-1} ile kaynağa geri yansıtılır
    (inverse mapping). Bu şekilde her çıkış pikseli için kaynak
    interpolasyon yapılır → delik kalmaz.

    cv2.warpPerspective parametreleri:
    -----------------------------------
    - INTER_LINEAR   : Bilineer interpolasyon
    - BORDER_CONSTANT: Sınır dışı piksel = siyah (0)

    Döndürür:
    ---------
    warpli_img1  : Dönüştürülmüş img1 (tuval boyutunda)
    yerlesik_img2: Yerleştirilmiş img2 (tuval boyutunda)
    tuval_boyutu : (genislik, yukseklik)
    oteleme_T    : Öteleme matrisi
    """
    tuval_boyutu, T = kansvas_boyutunu_hesapla(img1, img2, H)
    w, h = tuval_boyutu

    # img1'i  (T · H) kompozit dönüşümü ile warpla
    # T öteleme gerekiyorsa negatif koordinatları pozitife taşır
    T_H = T @ H
    warpli_img1 = cv2.warpPerspective(
        img1, T_H, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    # img2'yi sadece T ile öteleme yap (referans görüntü)
    warpli_img2 = cv2.warpPerspective(
        img2, T, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    return warpli_img1, warpli_img2, tuval_boyutu, T


# -----------------------------------------------------------------------
# ADIM 6: GÖRÜNTÜ BİRLEŞTİRME & ALPHA BLENDING
# -----------------------------------------------------------------------

def alpha_blending_birlestir(warp1: np.ndarray, warp2: np.ndarray,
                              blend_genisligi: int = 80) -> np.ndarray:
    """
    İki warplanmış görüntüyü örtüşme bölgesinde lineer alpha blending ile
    birleştirir. Örtüşme dışındaki bölgeler direkt kopyalanır.

    Alpha Blending Teorisi:
    -----------------------
    Örtüşme bölgesinde her piksel için:
        alpha(x) = 0.0 → 1.0  (soldaki görüntüden sağdakine doğru artar)
        sonuc(x) = (1 - alpha) * warp1(x) + alpha * warp2(x)

    Bu lineer geçiş "feathering" olarak da bilinir.
    Keskin dikişi (seam) yumuşatır.

    Alternatif: Multi-band blending (Laplacian pyramid) daha gelişmiş
    bir yöntemdir ancak bu ödevde lineer blending yeterlidir.

    Parametreler:
    -------------
    warp1, warp2      : Aynı boyuttaki warplanmış BGR görüntüler
    blend_genisligi   : Örtüşme bölgesinde blend yapılacak piksel genişliği

    Döndürür:
    ---------
    panorama : Birleştirilmiş BGR görüntü
    """
    h, w = warp1.shape[:2]

    # Her görüntü için maske: pikselin dolu olduğu yerlerde 1
    maske1 = (warp1.sum(axis=2) > 0).astype(np.float32)  # (h, w)
    maske2 = (warp2.sum(axis=2) > 0).astype(np.float32)  # (h, w)

    # Örtüşme maskesi: her iki görüntünün de dolu olduğu bölge
    ortusme = maske1 * maske2  # (h, w)

    # Yalnızca warp1 veya yalnızca warp2 olan bölgeler
    yalniz_w1 = maske1 * (1 - maske2)
    yalniz_w2 = maske2 * (1 - maske1)

    # Panoramayı float olarak başlat
    panorama = np.zeros_like(warp1, dtype=np.float32)

    # Yalnızca tek görüntünün kapsadığı bölgeler direkt kopyalanır
    panorama += warp1.astype(np.float32) * yalniz_w1[:, :, np.newaxis]
    panorama += warp2.astype(np.float32) * yalniz_w2[:, :, np.newaxis]

    # --- Örtüşme bölgesinde lineer alpha blending ---
    # Örtüşme bölgesinin sütun sınırlarını bul
    ortusme_sutunlar = np.where(ortusme.sum(axis=0) > 0)[0]

    if len(ortusme_sutunlar) > 0:
        x_baslangic = ortusme_sutunlar[0]
        x_bitis     = ortusme_sutunlar[-1]
        bolge_gen   = x_bitis - x_baslangic + 1
        efektif_blend = min(blend_genisligi, bolge_gen)

        for y in range(h):
            for x_idx, x in enumerate(range(x_baslangic,
                                             x_baslangic + efektif_blend)):
                if x >= w:
                    break
                if ortusme[y, x] == 0:
                    continue
                alpha = x_idx / max(efektif_blend - 1, 1)
                piksel = ((1 - alpha) * warp1[y, x].astype(np.float32) +
                           alpha      * warp2[y, x].astype(np.float32))
                panorama[y, x] = piksel

        # Ortanın kalanı (blend bölgesi dışındaki örtüşme) → warp2 kullan
        for x in range(x_baslangic + efektif_blend, x_bitis + 1):
            if x >= w:
                break
            col_mask = ortusme[:, x]
            panorama[:, x] = np.where(
                col_mask[:, np.newaxis] > 0,
                warp2[:, x].astype(np.float32),
                panorama[:, x]
            )

    panorama_uint8 = np.clip(panorama, 0, 255).astype(np.uint8)
    return panorama_uint8


# -----------------------------------------------------------------------
# GÖRÜNTÜ EŞLEŞTİRME GÖRSELİ
# -----------------------------------------------------------------------

def eslestirme_gorseli_olustur(img1, img2, kp1, kp2,
                                eslesmeler, maske=None,
                                maks_goster=50):
    """
    Eşleşen anahtar noktaları iki görüntü üzerinde görselleştirir.
    İnlier (yeşil) ve outlier (kırmızı) ayrımı yapılır.
    """
    if maske is not None:
        inlier_eslesmeler  = [eslesmeler[i] for i in range(len(eslesmeler))
                               if maske[i]]
        outlier_eslesmeler = [eslesmeler[i] for i in range(len(eslesmeler))
                               if not maske[i]]
        # Sınırlı sayıda göster
        goster = (inlier_eslesmeler[:maks_goster] +
                  outlier_eslesmeler[:max(0, maks_goster -
                                          len(inlier_eslesmeler))])
        eslesmeler_goster = goster
    else:
        eslesmeler_goster = eslesmeler[:maks_goster]

    gors = cv2.drawMatches(
        img1, kp1, img2, kp2,
        eslesmeler_goster, None,
        matchColor=(0, 255, 0),
        singlePointColor=(255, 0, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    return gors


# -----------------------------------------------------------------------
# ANAHTAR NOKTAYI GÖRSELLEŞTİR
# -----------------------------------------------------------------------

def keypoint_gorseli_olustur(img: np.ndarray,
                              keypoints) -> np.ndarray:
    """
    Görüntü üzerindeki anahtar noktaları çizer (ölçek dairesi + yön).
    """
    gors = cv2.drawKeypoints(
        img, keypoints, None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        color=(0, 200, 255)
    )
    return gors


# -----------------------------------------------------------------------
# ÇOK GÖRÜNTÜLÜ PANORAMA (Sıralı Birleştirme)
# -----------------------------------------------------------------------

def cok_goruntulu_panorama(goruntu_listesi: list,
                            oran_esigi: float = 0.75,
                            ransac_esigi: float = 4.0,
                            blend_gen: int = 80,
                            cikti_klas: str = "cikti") -> np.ndarray:
    """
    N adet görüntüyü sıralı (sequential) birleştirme ile panorama oluşturur.

    Strateji:
    ---------
    - Sol → Sağ yönünde sıralı birleştirme
    - Her adımda mevcut panorama ile bir sonraki görüntü birleştirilir
    - Homografi her adımda taze hesaplanır

    Parametreler:
    -------------
    goruntu_listesi : BGR görüntü listesi (sıralı)
    oran_esigi      : Lowe ratio test eşiği
    ransac_esigi    : RANSAC piksel eşiği
    blend_gen       : Blending bölgesi genişliği (piksel)
    cikti_klas      : Ara sonuçların kaydedileceği klasör

    Döndürür:
    ---------
    panorama : Son panoramik görüntü
    """
    os.makedirs(cikti_klas, exist_ok=True)

    if len(goruntu_listesi) < 2:
        raise ValueError("En az 2 görüntü gereklidir!")

    panorama = goruntu_listesi[0].copy()
    ara_sonuclari_kaydet(panorama, "adim_00_ilk_goruntu.jpg", cikti_klas)

    for i in range(1, len(goruntu_listesi)):
        print(f"\n{'='*60}")
        print(f"ADIM {i}: Görüntü {i} → Panorama ile birleştiriliyor...")
        print(f"{'='*60}")

        sonraki = goruntu_listesi[i]

        # --- 2. Anahtar nokta & descriptor ---
        print("\n[2] SIFT Anahtar Nokta Tespiti:")
        kp_pan, desc_pan = sift_keypoint_ve_descriptor(panorama)
        kp_son, desc_son = sift_keypoint_ve_descriptor(sonraki)

        # Görsel: anahtar noktalar
        kp_gors_pan = keypoint_gorseli_olustur(panorama, kp_pan)
        kp_gors_son = keypoint_gorseli_olustur(sonraki, kp_son)
        ara_sonuclari_kaydet(kp_gors_pan,
                             f"adim_{i:02d}_kp_panorama.jpg", cikti_klas)
        ara_sonuclari_kaydet(kp_gors_son,
                             f"adim_{i:02d}_kp_sonraki.jpg", cikti_klas)

        if desc_pan is None or desc_son is None:
            print("  [HATA] Descriptor hesaplanamadı, atlanıyor.")
            continue

        # --- 3. Özellik eşleştirme ---
        print("\n[3] Özellik Eşleştirme (BFMatcher + Lowe Ratio Test):")
        eslesmeler = ozellikleri_eslestir(desc_son, desc_pan, oran_esigi)

        if len(eslesmeler) < 4:
            print("  [HATA] Yetersiz eşleşme, bu görüntü atlanıyor.")
            continue

        # --- 4. Homografi ---
        print("\n[4] Homografi Hesaplama (RANSAC):")
        # sonraki → panorama yönünde homografi
        H, maske = homografi_hesapla(kp_son, kp_pan, eslesmeler, ransac_esigi)

        if H is None:
            print("  [HATA] Homografi hesaplanamadı, atlanıyor.")
            continue

        # Eşleşme görseli (inlier/outlier)
        inlier_maske_liste = (maske.ravel().tolist()
                               if maske is not None else None)
        eslesme_gors = eslestirme_gorseli_olustur(
            sonraki, panorama, kp_son, kp_pan,
            eslesmeler, inlier_maske_liste
        )
        ara_sonuclari_kaydet(eslesme_gors,
                             f"adim_{i:02d}_eslesmeler.jpg", cikti_klas)

        # --- 5. Warping ---
        print("\n[5] Görüntü Warping (Perspektif Dönüşümü):")
        warp_son, warp_pan, _, _ = goruntuleri_warpla(sonraki, panorama, H)

        ara_sonuclari_kaydet(warp_son,
                             f"adim_{i:02d}_warp_sonraki.jpg", cikti_klas)
        ara_sonuclari_kaydet(warp_pan,
                             f"adim_{i:02d}_warp_panorama.jpg", cikti_klas)

        # --- 6. Alpha Blending ---
        print("\n[6] Alpha Blending ile Birleştirme:")
        panorama = alpha_blending_birlestir(warp_son, warp_pan, blend_gen)

        # Kenar kırpma (siyah sınırları temizle)
        panorama = siyah_kenarlari_kirp(panorama)

        ara_sonuclari_kaydet(panorama,
                             f"adim_{i:02d}_panorama.jpg", cikti_klas)
        print(f"\n  ✓ Adım {i} tamamlandı. "
              f"Panorama boyutu: {panorama.shape[1]}x{panorama.shape[0]}")

    return panorama


# -----------------------------------------------------------------------
# SIYAH KENAR KIRPMA
# -----------------------------------------------------------------------

def siyah_kenarlari_kirp(img: np.ndarray,
                          esik: int = 5) -> np.ndarray:
    """
    Warping sonrası oluşan siyah kenar piksellerini kırpar.

    İşlem:
    ------
    Her satır ve sütun için maksimum piksel değeri hesaplanır.
    Eşik değerinin altındaki kenar satır/sütunlar atılır.

    Parametreler:
    -------------
    img  : BGR görüntü
    esik : Geçerli piksel için minimum parlaklık eşiği

    Döndürür:
    ---------
    Kırpılmış görüntü
    """
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Satır ve sütunların maksimum piksel değerleri
    satir_maks = gri.max(axis=1)
    sutun_maks = gri.max(axis=0)

    # Geçerli satır/sütun indisleri
    gecerli_satirlar = np.where(satir_maks > esik)[0]
    gecerli_sutunlar = np.where(sutun_maks > esik)[0]

    if len(gecerli_satirlar) == 0 or len(gecerli_sutunlar) == 0:
        return img

    y1, y2 = gecerli_satirlar[0], gecerli_satirlar[-1] + 1
    x1, x2 = gecerli_sutunlar[0], gecerli_sutunlar[-1] + 1

    return img[y1:y2, x1:x2]


# -----------------------------------------------------------------------
# ÖRNEK GÖRÜNTÜ ÜRETME (Test Amaçlı)
# -----------------------------------------------------------------------

def ornek_goruntular_olustur(n: int = 3,
                              genislik: int = 640,
                              yukseklik: int = 480,
                              ortusme_orani: float = 0.4,
                              klas: str = "ornek_goruntuler") -> list:
    """
    Gerçek görüntü yoksa test amacıyla sentetik örtüşen görüntüler üretir.

    Yöntem:
    -------
    - Geniş bir sahne görüntüsü oluşturulur (şekiller + dokular)
    - Sahne eşit dilimler halinde kırpılır (örtüşme ile)
    - Her dilim bağımsız bir görüntü olarak kaydedilir

    Parametreler:
    -------------
    n              : Üretilecek görüntü sayısı
    genislik       : Her görüntünün genişliği (piksel)
    yukseklik      : Her görüntünün yüksekliği (piksel)
    ortusme_orani  : Komşu görüntüler arasındaki örtüşme oranı (0-1)
    klas           : Kaydedilecek klasör

    Döndürür:
    ---------
    goruntu_yollari : Kaydedilen görüntülerin yol listesi
    """
    os.makedirs(klas, exist_ok=True)

    # Panorama sahnesinin toplam genişliği
    adim = int(genislik * (1 - ortusme_orani))
    sahne_gen = genislik + adim * (n - 1)

    # Arka plan: degrade
    sahne = np.zeros((yukseklik, sahne_gen, 3), dtype=np.uint8)
    for x in range(sahne_gen):
        oran = x / sahne_gen
        sahne[:, x] = [int(30 + 150 * oran),
                        int(60 + 100 * (1 - oran)),
                        int(100 + 100 * np.sin(np.pi * oran))]

    # Rastgele şekiller ekle (anahtar nokta kaynağı)
    np.random.seed(42)
    rng = np.random.default_rng(42)

    # Dikdörtgenler
    for _ in range(25):
        x = rng.integers(0, sahne_gen - 60)
        y = rng.integers(0, yukseklik - 60)
        bw = rng.integers(30, 90)
        bh = rng.integers(30, 90)
        renk = tuple(int(c) for c in rng.integers(50, 255, 3))
        cv2.rectangle(sahne, (x, y), (x + bw, y + bh), renk, -1)

    # Daireler
    for _ in range(20):
        cx = rng.integers(30, sahne_gen - 30)
        cy = rng.integers(30, yukseklik - 30)
        r  = rng.integers(15, 50)
        renk = tuple(int(c) for c in rng.integers(50, 255, 3))
        cv2.circle(sahne, (cx, cy), r, renk, -1)

    # Yazılar (iyi özellik kaynağı)
    etiketler = ["CAM", "TREE", "ROAD", "SIGN", "HOUSE",
                 "PARK", "LAKE", "HILL", "DOOR", "WALL"]
    for j in range(min(10, len(etiketler))):
        x = rng.integers(0, sahne_gen - 150)
        y = rng.integers(40, yukseklik - 10)
        cv2.putText(sahne, etiketler[j], (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (255, 255, 255), 2, cv2.LINE_AA)

    # Gaussian blur → gerçekçilik
    sahne = cv2.GaussianBlur(sahne, (3, 3), 0)

    # Sahneyi dilimlere böl
    yollar = []
    for i in range(n):
        x_baslangic = i * adim
        x_bitis = x_baslangic + genislik
        dilim = sahne[:, x_baslangic:x_bitis].copy()

        # Hafif perspektif bozulma ekle (gerçek kamera simülasyonu)
        if i > 0:
            kose_src = np.float32([
                [0, 0], [genislik, 0],
                [genislik, yukseklik], [0, yukseklik]
            ])
            boz = rng.integers(-15, 15, (4, 2)).astype(np.float32)
            kose_dst = kose_src + boz
            M = cv2.getPerspectiveTransform(kose_src, kose_dst)
            dilim = cv2.warpPerspective(dilim, M, (genislik, yukseklik))

        yol = os.path.join(klas, f"goruntu_{i+1:02d}.jpg")
        cv2.imwrite(yol, dilim)
        yollar.append(yol)
        print(f"  Örnek görüntü oluşturuldu: {yol}")

    return yollar


# -----------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------

def main():
    """
    Ana fonksiyon: Komut satırından görüntü yolları alır veya örnek
    görüntüler oluşturur ve panorama pipeline'ını çalıştırır.

    Kullanım:
        python panorama_stitching.py                          # Örnek görüntü
        python panorama_stitching.py g1.jpg g2.jpg g3.jpg    # Kendi görüntüler
    """
    CIKTI_KLAS  = "cikti_panorama"
    ORAN_ESIGI  = 0.75   # Lowe ratio test
    RANSAC_ESIGI = 4.0   # piksel
    BLEND_GEN   = 100    # blending genişliği (piksel)

    print("=" * 65)
    print("  PANORAMİK GÖRÜNTÜ OLUŞTURMA")
    print("  Bilgisayarlı Görü - Yüksek Lisans Ödevi")
    print("=" * 65)

    # --- Görüntü kaynağı ---
    if len(sys.argv) > 2:
        goruntu_yollari = sys.argv[1:]
        print(f"\nKomut satırından {len(goruntu_yollari)} görüntü alındı.")
    else:
        print("\nGörüntü bulunamadı → Örnek görüntüler oluşturuluyor...\n")
        goruntu_yollari = ornek_goruntular_olustur(
            n=3, genislik=640, yukseklik=480,
            ortusme_orani=0.40, klas="ornek_goruntuler"
        )

    # --- Görüntü yükleme ---
    print(f"\n[1] Görüntü Yükleme ({len(goruntu_yollari)} dosya):")
    goruntular = []
    for yol in goruntu_yollari:
        img = goruntu_yukle(yol)
        goruntular.append(img)
        print(f"  {yol}  →  {img.shape[1]}x{img.shape[0]} px")

    # --- Pipeline ---
    panorama = cok_goruntulu_panorama(
        goruntu_listesi=goruntular,
        oran_esigi=ORAN_ESIGI,
        ransac_esigi=RANSAC_ESIGI,
        blend_gen=BLEND_GEN,
        cikti_klas=CIKTI_KLAS
    )

    # --- Final çıktı ---
    final_yol = os.path.join(CIKTI_KLAS, "PANORAMA_FINAL.jpg")
    cv2.imwrite(final_yol, panorama)
    print(f"\n{'='*65}")
    print(f"  ✓ PANORAMİK GÖRÜNTÜ OLUŞTURULDU!")
    print(f"  Boyut : {panorama.shape[1]} x {panorama.shape[0]} piksel")
    print(f"  Dosya : {final_yol}")
    print(f"  Ara   : {CIKTI_KLAS}/ klasöründe")
    print(f"{'='*65}")

    return panorama


# -----------------------------------------------------------------------
if __name__ == "__main__":
    panorama = main()