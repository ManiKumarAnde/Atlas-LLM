/**
 * cartography.js — Vintage Cartographic Grid & Astrolabe Canvas Renderer
 * Renders delicate latitude/longitude arcs, coordinate marks, and subtle compass geometry.
 */

(function () {
  const canvas = document.getElementById('cartographyCanvas');
  if (!canvas) return;

  const ctx = canvas.getContext('2d');
  let width = 0;
  let height = 0;
  let animationFrameId;
  let rotation = 0;

  function resize() {
    const rect = canvas.parentElement.getBoundingClientRect();
    width = canvas.width = rect.width;
    height = canvas.height = rect.height;
    draw();
  }

  function draw() {
    ctx.clearRect(0, 0, width, height);

    const isDark = document.body.classList.contains('dark-contrast');
    const goldColor = isDark ? 'rgba(223, 190, 122, 0.08)' : 'rgba(180, 145, 80, 0.09)';
    const gridColor = isDark ? 'rgba(223, 190, 122, 0.04)' : 'rgba(180, 145, 80, 0.05)';
    const textColor = isDark ? 'rgba(223, 190, 122, 0.25)' : 'rgba(160, 130, 70, 0.3)';

    ctx.save();

    // 1. Longitude Vertical Curved Arcs (Mercator / Spherical Projection)
    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 6]);

    const numLongLines = 8;
    const spacing = width / (numLongLines + 1);

    for (let i = 1; i <= numLongLines; i++) {
      const x = i * spacing;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      const curvature = (x - width / 2) * 0.15;
      ctx.quadraticCurveTo(x + curvature, height / 2, x, height);
      ctx.stroke();

      // Coordinate labels at top
      ctx.fillStyle = textColor;
      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      const deg = (i - 4) * 30;
      const label = deg === 0 ? '0°' : (deg < 0 ? `${Math.abs(deg)}°W` : `${deg}°E`);
      ctx.fillText(label, x, 24);
    }

    // 2. Latitude Horizontal Arcs
    const numLatLines = 6;
    const latSpacing = height / (numLatLines + 1);
    for (let j = 1; j <= numLatLines; j++) {
      const y = j * latSpacing;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.quadraticCurveTo(width / 2, y + 20, width, y);
      ctx.stroke();

      // Latitude label on right
      const latDeg = (3 - j) * 20;
      const latLabel = latDeg === 0 ? 'EQ' : (latDeg > 0 ? `${latDeg}°N` : `${Math.abs(latDeg)}°S`);
      ctx.fillText(latLabel, width - 24, y - 4);
    }

    // 3. Subtle Astrolabe / Celestial Rings in Center
    ctx.setLineDash([]);
    ctx.strokeStyle = goldColor;
    const centerX = width / 2;
    const centerY = height * 0.32;
    const radius = Math.min(width, height) * 0.38;

    // Major Coordinate Circle
    ctx.beginPath();
    ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
    ctx.stroke();

    // Secondary concentric ring
    ctx.beginPath();
    ctx.arc(centerX, centerY, radius * 0.75, 0, Math.PI * 2);
    ctx.stroke();

    // Tilted Orbital Ellipse with subtle rotation
    ctx.save();
    ctx.translate(centerX, centerY);
    ctx.rotate(rotation);
    ctx.beginPath();
    ctx.ellipse(0, 0, radius * 1.15, radius * 0.45, Math.PI / 4, 0, Math.PI * 2);
    ctx.stroke();

    // Crosshairs
    ctx.setLineDash([2, 4]);
    ctx.beginPath();
    ctx.moveTo(-radius * 1.2, 0);
    ctx.lineTo(radius * 1.2, 0);
    ctx.moveTo(0, -radius * 1.2);
    ctx.lineTo(0, radius * 1.2);
    ctx.stroke();
    ctx.restore();

    ctx.restore();
  }

  function animate() {
    rotation += 0.0003;
    draw();
    animationFrameId = requestAnimationFrame(animate);
  }

  window.addEventListener('resize', resize);
  setTimeout(() => {
    resize();
    animate();
  }, 100);

  window.AtlasCartography = { redraw: draw };
})();
