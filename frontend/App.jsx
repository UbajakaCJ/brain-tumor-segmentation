import React, { useState, useCallback, useRef } from 'react';
import { Upload, Brain, Activity, AlertCircle, CheckCircle2, Loader2, ZoomIn, ZoomOut, RotateCcw, Download, Info, X } from 'lucide-react';

// ============================================================
// Brain Tumor Segmentation MVP
// Medical-grade UI for MRI analysis
// ============================================================

const API_URL = 'http://localhost:8000';

// Color scheme for tumor regions
const TUMOR_COLORS = {
  ncr: { name: 'Necrotic Core', color: '#EF4444', bg: 'rgba(239, 68, 68, 0.1)', description: 'Dead tissue at tumor center' },
  ed: { name: 'Edema', color: '#22C55E', bg: 'rgba(34, 197, 94, 0.1)', description: 'Swelling around the tumor' },
  et: { name: 'Enhancing Tumor', color: '#3B82F6', bg: 'rgba(59, 130, 246, 0.1)', description: 'Active tumor tissue' },
};

export default function BrainTumorSegmentation() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [viewMode, setViewMode] = useState('overlay'); // 'original', 'mask', 'overlay'
  const [zoom, setZoom] = useState(1);
  const [showInfo, setShowInfo] = useState(false);
  const fileInputRef = useRef(null);

  const handleFileSelect = useCallback((selectedFile) => {
    if (selectedFile) {
      setFile(selectedFile);
      setError(null);
      setResult(null);
      
      // Create preview for image files
      if (selectedFile.type.startsWith('image/')) {
        const reader = new FileReader();
        reader.onload = (e) => setPreview(e.target.result);
        reader.readAsDataURL(selectedFile);
      } else {
        setPreview(null);
      }
    }
  }, []);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    const droppedFile = e.dataTransfer.files[0];
    handleFileSelect(droppedFile);
  }, [handleFileSelect]);

  const handleDragOver = useCallback((e) => {
    e.preventDefault();
  }, []);

  const processImage = async () => {
    if (!file) return;

    setIsProcessing(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append('file', file);

      const response = await fetch(`${API_URL}/segment`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || 'Segmentation failed');
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message || 'Failed to process image. Please ensure the API server is running.');
    } finally {
      setIsProcessing(false);
    }
  };

  const resetAll = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setError(null);
    setZoom(1);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const downloadResult = () => {
    if (!result) return;
    
    const link = document.createElement('a');
    link.href = `data:image/png;base64,${result.overlay_image}`;
    link.download = `segmentation_${file.name.split('.')[0]}.png`;
    link.click();
  };

  const getCurrentImage = () => {
    if (!result) return null;
    switch (viewMode) {
      case 'original': return result.original_image;
      case 'mask': return result.segmentation_mask;
      case 'overlay': return result.overlay_image;
      default: return result.overlay_image;
    }
  };

  return (
    <div style={styles.container}>
      {/* Ambient background */}
      <div style={styles.ambientBg} />
      
      {/* Header */}
      <header style={styles.header}>
        <div style={styles.headerContent}>
          <div style={styles.logoSection}>
            <div style={styles.logoIcon}>
              <Brain size={28} color="#60A5FA" />
            </div>
            <div>
              <h1 style={styles.title}>NeuroScan AI</h1>
              <p style={styles.subtitle}>Brain Tumor Segmentation</p>
            </div>
          </div>
          <button 
            style={styles.infoButton}
            onClick={() => setShowInfo(!showInfo)}
          >
            <Info size={20} />
          </button>
        </div>
      </header>

      {/* Info Modal */}
      {showInfo && (
        <div style={styles.modalOverlay} onClick={() => setShowInfo(false)}>
          <div style={styles.modal} onClick={(e) => e.stopPropagation()}>
            <div style={styles.modalHeader}>
              <h2 style={styles.modalTitle}>About This Tool</h2>
              <button style={styles.closeButton} onClick={() => setShowInfo(false)}>
                <X size={20} />
              </button>
            </div>
            <div style={styles.modalContent}>
              <p style={styles.modalText}>
                This AI-powered tool uses a <strong>U-Net deep learning model</strong> trained on the 
                BraTS 2020 dataset to automatically segment brain tumors from MRI scans.
              </p>
              <h3 style={styles.modalSubtitle}>Tumor Regions Detected:</h3>
              <div style={styles.regionList}>
                {Object.entries(TUMOR_COLORS).map(([key, value]) => (
                  <div key={key} style={styles.regionItem}>
                    <div style={{...styles.regionDot, backgroundColor: value.color}} />
                    <div>
                      <strong>{value.name}</strong>
                      <p style={styles.regionDesc}>{value.description}</p>
                    </div>
                  </div>
                ))}
              </div>
              <div style={styles.disclaimer}>
                <AlertCircle size={16} />
                <span>For research purposes only. Not for clinical diagnosis.</span>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Main Content */}
      <main style={styles.main}>
        <div style={styles.contentWrapper}>
          
          {/* Upload Section */}
          {!result && (
            <div style={styles.uploadSection}>
              <div
                style={{
                  ...styles.dropZone,
                  ...(file ? styles.dropZoneWithFile : {}),
                }}
                onDrop={handleDrop}
                onDragOver={handleDragOver}
                onClick={() => fileInputRef.current?.click()}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".h5,.hdf5,.png,.jpg,.jpeg,.nii,.nii.gz"
                  style={styles.hiddenInput}
                  onChange={(e) => handleFileSelect(e.target.files[0])}
                />
                
                {!file ? (
                  <>
                    <div style={styles.uploadIcon}>
                      <Upload size={40} color="#60A5FA" />
                    </div>
                    <h2 style={styles.uploadTitle}>Upload Brain MRI Scan</h2>
                    <p style={styles.uploadSubtitle}>
                      Drag & drop or click to select
                    </p>
                    <p style={styles.uploadFormats}>
                      Supports: H5, PNG, JPG, JPEG
                    </p>
                  </>
                ) : (
                  <div style={styles.filePreviewContainer}>
                    {preview ? (
                      <img src={preview} alt="Preview" style={styles.previewImage} />
                    ) : (
                      <div style={styles.fileIcon}>
                        <Brain size={48} color="#60A5FA" />
                      </div>
                    )}
                    <div style={styles.fileInfo}>
                      <p style={styles.fileName}>{file.name}</p>
                      <p style={styles.fileSize}>
                        {(file.size / 1024).toFixed(1)} KB
                      </p>
                    </div>
                  </div>
                )}
              </div>

              {file && (
                <div style={styles.actionButtons}>
                  <button
                    style={styles.secondaryButton}
                    onClick={resetAll}
                  >
                    <RotateCcw size={18} />
                    Reset
                  </button>
                  <button
                    style={{
                      ...styles.primaryButton,
                      ...(isProcessing ? styles.buttonDisabled : {}),
                    }}
                    onClick={processImage}
                    disabled={isProcessing}
                  >
                    {isProcessing ? (
                      <>
                        <Loader2 size={18} style={styles.spinner} />
                        Analyzing...
                      </>
                    ) : (
                      <>
                        <Activity size={18} />
                        Analyze Scan
                      </>
                    )}
                  </button>
                </div>
              )}

              {error && (
                <div style={styles.errorBox}>
                  <AlertCircle size={20} />
                  <span>{error}</span>
                </div>
              )}
            </div>
          )}

          {/* Results Section */}
          {result && (
            <div style={styles.resultsSection}>
              {/* Success Banner */}
              <div style={styles.successBanner}>
                <CheckCircle2 size={20} />
                <span>Analysis Complete</span>
              </div>

              <div style={styles.resultsGrid}>
                {/* Image Viewer */}
                <div style={styles.viewerPanel}>
                  <div style={styles.viewerHeader}>
                    <div style={styles.viewTabs}>
                      {['original', 'mask', 'overlay'].map((mode) => (
                        <button
                          key={mode}
                          style={{
                            ...styles.viewTab,
                            ...(viewMode === mode ? styles.viewTabActive : {}),
                          }}
                          onClick={() => setViewMode(mode)}
                        >
                          {mode.charAt(0).toUpperCase() + mode.slice(1)}
                        </button>
                      ))}
                    </div>
                    <div style={styles.viewerControls}>
                      <button 
                        style={styles.iconButton}
                        onClick={() => setZoom(z => Math.max(0.5, z - 0.25))}
                      >
                        <ZoomOut size={18} />
                      </button>
                      <span style={styles.zoomLabel}>{Math.round(zoom * 100)}%</span>
                      <button 
                        style={styles.iconButton}
                        onClick={() => setZoom(z => Math.min(3, z + 0.25))}
                      >
                        <ZoomIn size={18} />
                      </button>
                    </div>
                  </div>
                  
                  <div style={styles.imageContainer}>
                    <img
                      src={`data:image/png;base64,${getCurrentImage()}`}
                      alt="Segmentation result"
                      style={{
                        ...styles.resultImage,
                        transform: `scale(${zoom})`,
                      }}
                    />
                  </div>
                </div>

                {/* Stats Panel */}
                <div style={styles.statsPanel}>
                  <h3 style={styles.statsPanelTitle}>Tumor Analysis</h3>
                  
                  <div style={styles.statsGrid}>
                    {result.tumor_regions && Object.entries(TUMOR_COLORS).map(([key, config]) => {
                      const region = result.tumor_regions[key];
                      if (!region) return null;
                      
                      return (
                        <div 
                          key={key} 
                          style={{
                            ...styles.statCard,
                            borderLeft: `4px solid ${config.color}`,
                          }}
                        >
                          <div style={styles.statHeader}>
                            <div style={{...styles.statDot, backgroundColor: config.color}} />
                            <span style={styles.statName}>{config.name}</span>
                          </div>
                          <div style={styles.statValue}>
                            {region.percentage.toFixed(2)}%
                          </div>
                          <div style={styles.statPixels}>
                            {region.pixels.toLocaleString()} px
                          </div>
                          <div style={styles.statBar}>
                            <div 
                              style={{
                                ...styles.statBarFill,
                                width: `${Math.min(100, region.percentage * 10)}%`,
                                backgroundColor: config.color,
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  {/* Total Tumor */}
                  {result.tumor_regions?.total && (
                    <div style={styles.totalCard}>
                      <div style={styles.totalHeader}>
                        <span>Total Tumor Volume</span>
                        <span style={styles.totalValue}>
                          {result.tumor_regions.total.percentage.toFixed(2)}%
                        </span>
                      </div>
                      <div style={styles.totalBar}>
                        <div 
                          style={{
                            ...styles.totalBarFill,
                            width: `${Math.min(100, result.tumor_regions.total.percentage * 5)}%`,
                          }}
                        />
                      </div>
                      <div style={styles.totalPixels}>
                        {result.tumor_regions.total.pixels.toLocaleString()} total pixels
                      </div>
                    </div>
                  )}

                  {/* Action Buttons */}
                  <div style={styles.resultActions}>
                    <button style={styles.downloadButton} onClick={downloadResult}>
                      <Download size={18} />
                      Download Result
                    </button>
                    <button style={styles.newScanButton} onClick={resetAll}>
                      <RotateCcw size={18} />
                      New Scan
                    </button>
                  </div>
                </div>
              </div>

              {/* Legend */}
              <div style={styles.legend}>
                <span style={styles.legendTitle}>Color Legend:</span>
                {Object.entries(TUMOR_COLORS).map(([key, config]) => (
                  <div key={key} style={styles.legendItem}>
                    <div style={{...styles.legendDot, backgroundColor: config.color}} />
                    <span>{config.name}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </main>

      {/* Footer */}
      <footer style={styles.footer}>
        <p>Powered by U-Net Deep Learning • BraTS 2020 Dataset</p>
        <p style={styles.footerDisclaimer}>
          ⚠️ For research and educational purposes only. Not intended for clinical diagnosis.
        </p>
      </footer>
    </div>
  );
}

// ============================================================
// Styles
// ============================================================
const styles = {
  container: {
    minHeight: '100vh',
    backgroundColor: '#0A0F1C',
    color: '#E2E8F0',
    fontFamily: "'SF Pro Display', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
    position: 'relative',
    overflow: 'hidden',
  },
  ambientBg: {
    position: 'fixed',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    background: `
      radial-gradient(ellipse at 20% 20%, rgba(59, 130, 246, 0.08) 0%, transparent 50%),
      radial-gradient(ellipse at 80% 80%, rgba(139, 92, 246, 0.06) 0%, transparent 50%),
      radial-gradient(ellipse at 50% 50%, rgba(6, 182, 212, 0.04) 0%, transparent 70%)
    `,
    pointerEvents: 'none',
    zIndex: 0,
  },
  header: {
    position: 'relative',
    zIndex: 10,
    borderBottom: '1px solid rgba(255, 255, 255, 0.06)',
    backgroundColor: 'rgba(10, 15, 28, 0.8)',
    backdropFilter: 'blur(20px)',
  },
  headerContent: {
    maxWidth: '1400px',
    margin: '0 auto',
    padding: '16px 24px',
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  logoSection: {
    display: 'flex',
    alignItems: 'center',
    gap: '12px',
  },
  logoIcon: {
    width: '48px',
    height: '48px',
    borderRadius: '12px',
    background: 'linear-gradient(135deg, rgba(59, 130, 246, 0.2), rgba(139, 92, 246, 0.2))',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    border: '1px solid rgba(59, 130, 246, 0.3)',
  },
  title: {
    fontSize: '24px',
    fontWeight: '600',
    color: '#F8FAFC',
    margin: 0,
    letterSpacing: '-0.5px',
  },
  subtitle: {
    fontSize: '13px',
    color: '#64748B',
    margin: 0,
  },
  infoButton: {
    width: '40px',
    height: '40px',
    borderRadius: '10px',
    border: '1px solid rgba(255, 255, 255, 0.1)',
    background: 'rgba(255, 255, 255, 0.05)',
    color: '#94A3B8',
    cursor: 'pointer',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    transition: 'all 0.2s',
  },
  main: {
    position: 'relative',
    zIndex: 10,
    minHeight: 'calc(100vh - 160px)',
    padding: '40px 24px',
  },
  contentWrapper: {
    maxWidth: '1400px',
    margin: '0 auto',
  },
  uploadSection: {
    maxWidth: '600px',
    margin: '0 auto',
  },
  dropZone: {
    border: '2px dashed rgba(59, 130, 246, 0.3)',
    borderRadius: '20px',
    padding: '60px 40px',
    textAlign: 'center',
    cursor: 'pointer',
    transition: 'all 0.3s ease',
    backgroundColor: 'rgba(59, 130, 246, 0.02)',
  },
  dropZoneWithFile: {
    borderColor: 'rgba(34, 197, 94, 0.4)',
    backgroundColor: 'rgba(34, 197, 94, 0.02)',
  },
  hiddenInput: {
    display: 'none',
  },
  uploadIcon: {
    width: '80px',
    height: '80px',
    borderRadius: '20px',
    background: 'linear-gradient(135deg, rgba(59, 130, 246, 0.1), rgba(139, 92, 246, 0.1))',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    margin: '0 auto 24px',
  },
  uploadTitle: {
    fontSize: '22px',
    fontWeight: '600',
    color: '#F1F5F9',
    margin: '0 0 8px 0',
  },
  uploadSubtitle: {
    fontSize: '15px',
    color: '#94A3B8',
    margin: '0 0 16px 0',
  },
  uploadFormats: {
    fontSize: '13px',
    color: '#64748B',
    margin: 0,
  },
  filePreviewContainer: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'center',
    gap: '16px',
  },
  previewImage: {
    maxWidth: '200px',
    maxHeight: '200px',
    borderRadius: '12px',
    border: '1px solid rgba(255, 255, 255, 0.1)',
  },
  fileIcon: {
    width: '80px',
    height: '80px',
    borderRadius: '16px',
    background: 'rgba(59, 130, 246, 0.1)',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
  },
  fileInfo: {
    textAlign: 'center',
  },
  fileName: {
    fontSize: '16px',
    fontWeight: '500',
    color: '#F1F5F9',
    margin: '0 0 4px 0',
  },
  fileSize: {
    fontSize: '13px',
    color: '#64748B',
    margin: 0,
  },
  actionButtons: {
    display: 'flex',
    gap: '12px',
    marginTop: '24px',
    justifyContent: 'center',
  },
  primaryButton: {
    display: 'flex',
    alignItems: 'center',
    gap: '8px',
    padding: '14px 28px',
    fontSize: '15px',
    fontWeight: '600',
    color: '#FFF',
    background: 'linear-gradient(135deg, #3B82F6, #8B5CF6)',
    border: 'none',
    borderRadius: '12px',
    cursor: 'pointer',
    transition: 'all 0.2s',
    boxShadow: '0 4px 20px rgba(59, 130, 246, 0.3)',
  },
  buttonDisabled: {
    opacity: 0.7,
    cursor: 'not-allowed',
  },
  secondaryButton: {
    display: 'flex',
    alignItems: 'center',
    gap: '8px',
    padding: '14px 24px',
    fontSize: '15px',
    fontWeight: '500',
    color: '#94A3B8',
    background: 'rgba(255, 255, 255, 0.05)',
    border: '1px solid rgba(255, 255, 255, 0.1)',
    borderRadius: '12px',
    cursor: 'pointer',
    transition: 'all 0.2s',
  },
  spinner: {
    animation: 'spin 1s linear infinite',
  },
  errorBox: {
    display: 'flex',
    alignItems: 'center',
    gap: '10px',
    padding: '14px 18px',
    marginTop: '20px',
    backgroundColor: 'rgba(239, 68, 68, 0.1)',
    border: '1px solid rgba(239, 68, 68, 0.3)',
    borderRadius: '12px',
    color: '#F87171',
    fontSize: '14px',
  },
  resultsSection: {
    width: '100%',
  },
  successBanner: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: '8px',
    padding: '10px 18px',
    backgroundColor: 'rgba(34, 197, 94, 0.1)',
    border: '1px solid rgba(34, 197, 94, 0.3)',
    borderRadius: '10px',
    color: '#4ADE80',
    fontSize: '14px',
    fontWeight: '500',
    marginBottom: '24px',
  },
  resultsGrid: {
    display: 'grid',
    gridTemplateColumns: '1fr 380px',
    gap: '24px',
  },
  viewerPanel: {
    backgroundColor: 'rgba(255, 255, 255, 0.02)',
    borderRadius: '20px',
    border: '1px solid rgba(255, 255, 255, 0.06)',
    overflow: 'hidden',
  },
  viewerHeader: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    padding: '16px 20px',
    borderBottom: '1px solid rgba(255, 255, 255, 0.06)',
    backgroundColor: 'rgba(0, 0, 0, 0.2)',
  },
  viewTabs: {
    display: 'flex',
    gap: '4px',
    padding: '4px',
    backgroundColor: 'rgba(255, 255, 255, 0.05)',
    borderRadius: '10px',
  },
  viewTab: {
    padding: '8px 16px',
    fontSize: '13px',
    fontWeight: '500',
    color: '#94A3B8',
    background: 'transparent',
    border: 'none',
    borderRadius: '8px',
    cursor: 'pointer',
    transition: 'all 0.2s',
  },
  viewTabActive: {
    color: '#FFF',
    background: 'rgba(59, 130, 246, 0.3)',
  },
  viewerControls: {
    display: 'flex',
    alignItems: 'center',
    gap: '8px',
  },
  iconButton: {
    width: '32px',
    height: '32px',
    borderRadius: '8px',
    border: '1px solid rgba(255, 255, 255, 0.1)',
    background: 'rgba(255, 255, 255, 0.05)',
    color: '#94A3B8',
    cursor: 'pointer',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
  },
  zoomLabel: {
    fontSize: '13px',
    color: '#64748B',
    minWidth: '48px',
    textAlign: 'center',
  },
  imageContainer: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    padding: '40px',
    minHeight: '400px',
    overflow: 'hidden',
    backgroundColor: '#000',
  },
  resultImage: {
    maxWidth: '100%',
    maxHeight: '500px',
    borderRadius: '8px',
    transition: 'transform 0.2s ease',
    imageRendering: 'pixelated',
  },
  statsPanel: {
    backgroundColor: 'rgba(255, 255, 255, 0.02)',
    borderRadius: '20px',
    border: '1px solid rgba(255, 255, 255, 0.06)',
    padding: '24px',
  },
  statsPanelTitle: {
    fontSize: '18px',
    fontWeight: '600',
    color: '#F1F5F9',
    margin: '0 0 20px 0',
  },
  statsGrid: {
    display: 'flex',
    flexDirection: 'column',
    gap: '12px',
  },
  statCard: {
    padding: '16px',
    backgroundColor: 'rgba(0, 0, 0, 0.2)',
    borderRadius: '12px',
  },
  statHeader: {
    display: 'flex',
    alignItems: 'center',
    gap: '8px',
    marginBottom: '8px',
  },
  statDot: {
    width: '10px',
    height: '10px',
    borderRadius: '50%',
  },
  statName: {
    fontSize: '14px',
    fontWeight: '500',
    color: '#CBD5E1',
  },
  statValue: {
    fontSize: '28px',
    fontWeight: '700',
    color: '#F8FAFC',
    marginBottom: '2px',
  },
  statPixels: {
    fontSize: '12px',
    color: '#64748B',
    marginBottom: '10px',
  },
  statBar: {
    height: '4px',
    backgroundColor: 'rgba(255, 255, 255, 0.1)',
    borderRadius: '2px',
    overflow: 'hidden',
  },
  statBarFill: {
    height: '100%',
    borderRadius: '2px',
    transition: 'width 0.5s ease',
  },
  totalCard: {
    marginTop: '20px',
    padding: '20px',
    background: 'linear-gradient(135deg, rgba(59, 130, 246, 0.1), rgba(139, 92, 246, 0.1))',
    borderRadius: '16px',
    border: '1px solid rgba(59, 130, 246, 0.2)',
  },
  totalHeader: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: '12px',
    fontSize: '14px',
    color: '#94A3B8',
  },
  totalValue: {
    fontSize: '24px',
    fontWeight: '700',
    color: '#F8FAFC',
  },
  totalBar: {
    height: '8px',
    backgroundColor: 'rgba(255, 255, 255, 0.1)',
    borderRadius: '4px',
    overflow: 'hidden',
    marginBottom: '8px',
  },
  totalBarFill: {
    height: '100%',
    background: 'linear-gradient(90deg, #3B82F6, #8B5CF6)',
    borderRadius: '4px',
    transition: 'width 0.5s ease',
  },
  totalPixels: {
    fontSize: '12px',
    color: '#64748B',
  },
  resultActions: {
    display: 'flex',
    flexDirection: 'column',
    gap: '10px',
    marginTop: '24px',
  },
  downloadButton: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    gap: '8px',
    padding: '14px',
    fontSize: '14px',
    fontWeight: '600',
    color: '#FFF',
    background: 'linear-gradient(135deg, #3B82F6, #8B5CF6)',
    border: 'none',
    borderRadius: '12px',
    cursor: 'pointer',
  },
  newScanButton: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    gap: '8px',
    padding: '14px',
    fontSize: '14px',
    fontWeight: '500',
    color: '#94A3B8',
    background: 'rgba(255, 255, 255, 0.05)',
    border: '1px solid rgba(255, 255, 255, 0.1)',
    borderRadius: '12px',
    cursor: 'pointer',
  },
  legend: {
    display: 'flex',
    alignItems: 'center',
    gap: '24px',
    marginTop: '24px',
    padding: '16px 24px',
    backgroundColor: 'rgba(255, 255, 255, 0.02)',
    borderRadius: '12px',
    border: '1px solid rgba(255, 255, 255, 0.06)',
  },
  legendTitle: {
    fontSize: '13px',
    color: '#64748B',
    fontWeight: '500',
  },
  legendItem: {
    display: 'flex',
    alignItems: 'center',
    gap: '8px',
    fontSize: '13px',
    color: '#94A3B8',
  },
  legendDot: {
    width: '12px',
    height: '12px',
    borderRadius: '3px',
  },
  footer: {
    position: 'relative',
    zIndex: 10,
    textAlign: 'center',
    padding: '24px',
    borderTop: '1px solid rgba(255, 255, 255, 0.06)',
    fontSize: '13px',
    color: '#64748B',
  },
  footerDisclaimer: {
    marginTop: '8px',
    fontSize: '12px',
    color: '#475569',
  },
  modalOverlay: {
    position: 'fixed',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    backgroundColor: 'rgba(0, 0, 0, 0.8)',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    zIndex: 100,
    backdropFilter: 'blur(8px)',
  },
  modal: {
    width: '90%',
    maxWidth: '500px',
    backgroundColor: '#1E293B',
    borderRadius: '20px',
    border: '1px solid rgba(255, 255, 255, 0.1)',
    overflow: 'hidden',
  },
  modalHeader: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    padding: '20px 24px',
    borderBottom: '1px solid rgba(255, 255, 255, 0.06)',
  },
  modalTitle: {
    fontSize: '18px',
    fontWeight: '600',
    color: '#F1F5F9',
    margin: 0,
  },
  closeButton: {
    width: '32px',
    height: '32px',
    borderRadius: '8px',
    border: 'none',
    background: 'rgba(255, 255, 255, 0.05)',
    color: '#94A3B8',
    cursor: 'pointer',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
  },
  modalContent: {
    padding: '24px',
  },
  modalText: {
    fontSize: '14px',
    lineHeight: 1.7,
    color: '#94A3B8',
    margin: '0 0 20px 0',
  },
  modalSubtitle: {
    fontSize: '14px',
    fontWeight: '600',
    color: '#CBD5E1',
    margin: '0 0 12px 0',
  },
  regionList: {
    display: 'flex',
    flexDirection: 'column',
    gap: '12px',
    marginBottom: '20px',
  },
  regionItem: {
    display: 'flex',
    alignItems: 'flex-start',
    gap: '12px',
  },
  regionDot: {
    width: '12px',
    height: '12px',
    borderRadius: '3px',
    marginTop: '4px',
    flexShrink: 0,
  },
  regionDesc: {
    fontSize: '12px',
    color: '#64748B',
    margin: '2px 0 0 0',
  },
  disclaimer: {
    display: 'flex',
    alignItems: 'center',
    gap: '8px',
    padding: '12px 14px',
    backgroundColor: 'rgba(251, 191, 36, 0.1)',
    borderRadius: '10px',
    fontSize: '12px',
    color: '#FCD34D',
  },
};

// Add keyframes for spinner animation
const styleSheet = document.createElement('style');
styleSheet.textContent = `
  @keyframes spin {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
  }
`;
document.head.appendChild(styleSheet);
