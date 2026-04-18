import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

void main() {
  runApp(const DrawingApp());
}

class DrawingApp extends StatelessWidget {
  const DrawingApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'EMG-IMU Painter',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        brightness: Brightness.dark,
        primarySwatch: Colors.cyan,
      ),
      home: const DrawingScreen(),
    );
  }
}

class Stroke {
  final List<Offset> points;
  final bool isEraser;
  Stroke({required this.points, this.isEraser = false});
}

class DrawingScreen extends StatefulWidget {
  const DrawingScreen({super.key});

  @override
  State<DrawingScreen> createState() => _DrawingScreenState();
}

class _DrawingScreenState extends State<DrawingScreen> {
  List<Stroke> strokes = [];
  Stroke? currentStroke;

  Offset cursorPos = const Offset(200, 300);
  bool isDrawing = false;
  bool isErasing = false;

  final FocusNode _focusNode = FocusNode();

  @override
  void dispose() {
    _focusNode.dispose();
    super.dispose();
  }

  void _handlePointerMove(PointerEvent event) {
    setState(() {
      cursorPos = event.localPosition;
      _updateStroke();
    });
  }

  void _handlePointerDown(PointerEvent event) {
    setState(() {
      isDrawing = true;
      _updateStroke();
    });
  }

  void _handlePointerUp(PointerEvent event) {
    setState(() {
      isDrawing = false;
      _updateStroke();
    });
  }

  void _updateStroke() {
    if (isDrawing || isErasing) {
      bool activeEraser = isErasing;
      if (currentStroke == null || currentStroke!.isEraser != activeEraser) {
        if (currentStroke != null) strokes.add(currentStroke!);
        currentStroke = Stroke(points: [cursorPos], isEraser: activeEraser);
      } else {
        currentStroke!.points.add(cursorPos);
      }
    } else {
      if (currentStroke != null) {
        strokes.add(currentStroke!);
        currentStroke = null;
      }
    }
  }

  void _handleKeyEvent(KeyEvent event) {
    if (event is KeyDownEvent) {
      if (event.logicalKey == LogicalKeyboardKey.keyE) {
        setState(() {
          isErasing = !isErasing;
          if (isErasing) isDrawing = false; // Mutually exclusive for simplicity
        });
      }
      if (event.logicalKey == LogicalKeyboardKey.keyD) {
        setState(() {
          isDrawing = !isDrawing;
          if (isDrawing) isErasing = false;
        });
      }
      if (event.logicalKey == LogicalKeyboardKey.keyC) {
        setState(() {
          strokes.clear();
          currentStroke = null;
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: KeyboardListener(
        focusNode: _focusNode,
        autofocus: true,
        onKeyEvent: _handleKeyEvent,
        child: MouseRegion(
          onHover: (event) => setState(() => cursorPos = event.localPosition),
          child: Listener(
            onPointerMove: _handlePointerMove,
            onPointerDown: _handlePointerDown,
            onPointerUp: _handlePointerUp,
            child: Stack(
              children: [
                CustomPaint(
                  size: Size.infinite,
                  painter: DrawingPainter(
                    strokes: List.from(strokes)..addAll(currentStroke != null ? [currentStroke!] : []),
                    cursorPos: cursorPos,
                    isDrawing: isDrawing,
                    isErasing: isErasing,
                  ),
                ),
                Positioned(
                  top: 40,
                  left: 20,
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      _StatusIndicator(label: "DRAWING (D)", isActive: isDrawing, color: Colors.cyan),
                      _StatusIndicator(label: "ERASING (E)", isActive: isErasing, color: Colors.redAccent),
                      const SizedBox(height: 10),
                      const Text("Pinch: Toggle Draw | Fist: Toggle Erase", style: TextStyle(color: Colors.grey)),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _StatusIndicator extends StatelessWidget {
  final String label;
  final bool isActive;
  final Color color;
  const _StatusIndicator({required this.label, required this.isActive, required this.color});

  @override
  Widget build(BuildContext context) {
    return Row(
      children: [
        Container(
          width: 12,
          height: 12,
          decoration: BoxDecoration(
            color: isActive ? color : Colors.grey[800],
            shape: BoxShape.circle,
            boxShadow: isActive ? [BoxShadow(color: color, blurRadius: 8)] : [],
          ),
        ),
        const SizedBox(width: 8),
        Text(label, style: TextStyle(color: isActive ? Colors.white : Colors.grey, fontWeight: isActive ? FontWeight.bold : FontWeight.normal)),
      ],
    );
  }
}

class DrawingPainter extends CustomPainter {
  final List<Stroke> strokes;
  final Offset cursorPos;
  final bool isDrawing;
  final bool isErasing;

  DrawingPainter({required this.strokes, required this.cursorPos, required this.isDrawing, required this.isErasing});

  @override
  void paint(Canvas canvas, Size size) {
    canvas.drawRect(Rect.fromLTWH(0, 0, size.width, size.height), Paint()..color = const Color(0xFF121212));

    for (var stroke in strokes) {
      final paint = Paint()
        ..color = stroke.isEraser ? const Color(0xFF121212) : Colors.cyan
        ..strokeWidth = stroke.isEraser ? 40.0 : 3.0
        ..strokeCap = StrokeCap.round
        ..strokeJoin = StrokeJoin.round
        ..style = PaintingStyle.stroke;

      if (stroke.points.isNotEmpty) {
        final path = Path();
        path.moveTo(stroke.points.first.dx, stroke.points.first.dy);
        for (var p in stroke.points) {
          path.lineTo(p.dx, p.dy);
        }
        canvas.drawPath(path, paint);
      }
    }

    // Cursor
    final cursorPaint = Paint()
      ..color = isErasing ? Colors.redAccent : (isDrawing ? Colors.cyan : Colors.white54)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.0;
    
    canvas.drawCircle(cursorPos, isErasing ? 20 : 6, cursorPaint);
    if (isDrawing || isErasing) {
      canvas.drawCircle(cursorPos, isErasing ? 20 : 6, cursorPaint..style = PaintingStyle.fill..color = cursorPaint.color.withOpacity(0.2));
    }
  }

  @override
  bool shouldRepaint(covariant DrawingPainter oldDelegate) => true;
}
